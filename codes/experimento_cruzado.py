"""Experimento cruzado entre datasets para detecção de splicing.

Três experimentos, cada um com os 7 cenários de features:
  cruzado : treina em 100% de um dataset e testa em 100% dos demais;
  holdout : em cada dataset, treina em 70% e testa nos 30% restantes do MESMO dataset;
  conjunto: treina com a união dos 70% de treino de cada dataset e testa na união dos 30%
            de teste (e em cada parte separadamente).

Em todos: (1) busca/carrega hiperparâmetros por (treino, cenário); (2) ajusta o modelo;
(3) estima o desempenho interno por CV agrupada (score da busca + predições out-of-fold,
usadas para escolher um limiar sem olhar o teste); (4) avalia com IC por bootstrap
(reamostrando por imagem de origem) e salva um CSV por experimento.
As divisões são agrupadas por imagem de origem: nenhuma origem fica em treino e teste.

Hiperparâmetros são salvos em:
    <pasta do script>/hyperparams/<dataset>/<cenario>.json              (cruzado)
    <pasta do script>/hyperparams/_holdout_70_30/<dataset>/<cenario>.json
    <pasta do script>/hyperparams/_conjunto_70_30/conjunto/<cenario>.json
"""

import argparse
from dataclasses import dataclass
import importlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    accuracy_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline

# Algumas versões do scikit-learn emitem este aviso ao usar GridSearchCV com n_jobs>1
# (joblib vs. sklearn.utils.parallel). É inofensivo e poluía a saída; filtramos só ele.
warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`",
    category=UserWarning,
)

EXTENSOES_IMAGEM = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
LIMIAR_PADRAO = 0.5

FEATURES_FREQUENCIA: tuple[str, ...] = (
    "ruido_mad_mediana",
    "ruido_mad_p90",
    "ruido_mad_p95",
    "ruido_mad_max",
    "ruido_mad_std",
    "ruido_mad_frac_alto",
    "z_ruido_mediana",
    "z_ruido_p90",
    "z_ruido_p95",
    "z_ruido_max",
    "z_ruido_std",
    "z_ruido_frac_alto",
    "pico_ream_mediana",
    "pico_ream_p90",
    "pico_ream_p95",
    "pico_ream_max",
    "pico_ream_std",
    "pico_ream_frac_alto",
    "z_ream_mediana",
    "z_ream_p90",
    "z_ream_p95",
    "z_ream_max",
    "z_ream_std",
    "z_ream_frac_alto",
)

FEATURES_GEOMETRICA: tuple[str, ...] = (
    "n_segmentos",
    "comp_soma",
    "comp_media",
    "comp_p90",
    "ang_std",
    "n_linhas",
    "vp1_presente",
    "vp1_votos_comp",
    "vp2_presente",
    "vp2_votos_comp",
    "razao_votos_vp2_vp1",
    "razao_votos_vp1_linhas",
)

FEATURES_MISTO: tuple[str, ...] = (
    "borda_halo_mediana",
    "borda_halo_p90",
    "borda_halo_p95",
    "borda_halo_max",
    "borda_halo_std",
    "borda_halo_frac_alto",
    "z_borda_mediana",
    "z_borda_p90",
    "z_borda_p95",
    "z_borda_max",
    "z_borda_std",
    "z_borda_frac_alto",
    "prnu_rms_mediana",
    "prnu_rms_p90",
    "prnu_rms_p95",
    "prnu_rms_max",
    "prnu_rms_std",
    "prnu_rms_frac_alto",
    "z_prnu_rms_mediana",
    "z_prnu_rms_p90",
    "z_prnu_rms_p95",
    "z_prnu_rms_max",
    "z_prnu_rms_std",
    "z_prnu_rms_frac_alto",
    "z_prnu_corr_anom_mediana",
    "z_prnu_corr_anom_p90",
    "z_prnu_corr_anom_p95",
    "z_prnu_corr_anom_max",
    "z_prnu_corr_anom_std",
    "z_prnu_corr_anom_frac_alto",
    "tem_ref_prnu",
    "frac_bloco_valido",
    "textura_var_mediana",
)

GRUPOS_FEATURES: dict[str, tuple[str, ...]] = {
    "frequencia": FEATURES_FREQUENCIA,
    "geometrica": FEATURES_GEOMETRICA,
    "misto": FEATURES_MISTO,
}

# Features que dependem de resolução/formato da imagem e podem virar "atalho"
# (o modelo aprenderia tamanho/formato do dataset em vez de evidência de adulteração).
# Use --sem-atalhos para removê-las e medir o quanto o resultado depende delas.
FEATURES_ATALHO_POTENCIAL: tuple[str, ...] = (
    "frac_bloco_valido",
    "tem_ref_prnu",
    "n_segmentos",
    "n_linhas",
    "comp_soma",
)


def _construir_sete_cenarios() -> dict[str, tuple[str, ...]]:
    """Gera os 7 cenários não vazios combinando frequência, geometria e misto."""
    cenarios: dict[str, tuple[str, ...]] = {}
    nomes = ("frequencia", "geometrica", "misto")
    for r in range(1, len(nomes) + 1):
        for comb in combinations(nomes, r):
            chave = "+".join(comb)
            cols: list[str] = []
            for grupo in comb:
                for col in GRUPOS_FEATURES[grupo]:
                    if col not in cols:
                        cols.append(col)
            cenarios[chave] = tuple(cols)
    return cenarios


CENARIOS_FEATURES: dict[str, tuple[str, ...]] = _construir_sete_cenarios()


@dataclass(frozen=True)
class DatasetSpec:
    """Especificação explícita de um dataset no pipeline."""

    nome: str
    data_rel_dir: str
    features_rel_csv: str
    subpastas_rotulos: tuple[tuple[str, int], ...]
    mapa_alvo: dict[str, int]


# Datasets explícitos (adicione novos DatasetSpec aqui quando novos datasets entrarem)
DATASETS_EXPLICITOS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        nome="columbia",
        data_rel_dir="data/columbia",
        features_rel_csv="analysis_results/features/columbia/dataset_features.csv",
        subpastas_rotulos=(("4cam_auth", 0), ("4cam_splc", 1)),
        mapa_alvo={"4cam_auth": 0, "4cam_splc": 1},
    ),
    DatasetSpec(
        nome="casia_v1",
        data_rel_dir="data/Casia_V1",
        features_rel_csv="analysis_results/features/casia_v1/dataset_features.csv",
        subpastas_rotulos=(("Au", 0), ("Sp", 1)),
        mapa_alvo={"Au": 0, "Sp": 1},
    ),
)

CHAVES_HIPERPARAMETROS = (
    "rf__n_estimators",
    "rf__max_depth",
    "rf__min_samples_leaf",
    "rf__min_samples_split",
    "rf__max_features",
    "rf__class_weight",
)

GRADE_COMPLETA_HIPERPARAMETROS: dict[str, list] = {
    "rf__n_estimators": [400, 500],
    "rf__max_depth": [8, 10],
    "rf__min_samples_leaf": [1, 2],
    "rf__min_samples_split": [2, 3, 4],
    "rf__max_features": ["sqrt", "log2"],
    "rf__class_weight": ["balanced", "balanced_subsample"],
}

METRICAS_BUSCA = ("acuracia", "precisao", "recall", "f1", "roc_auc", "pr_auc")


# ----------------------------------------------------------------------------
# Hiperparâmetros: um JSON por (dataset de treino, cenário)
# ----------------------------------------------------------------------------
def _caminho_hiperparametros(base_dir: Path, dataset: str, cenario: str) -> Path:
    """hyperparams/<dataset>/<cenario>.json (o '+' do cenário é válido em nome de arquivo)."""
    return base_dir / dataset / f"{cenario}.json"


def _carregar_hiperparametros(caminho_json: Path, n_features: int) -> dict[str, object] | None:
    """Carrega os melhores hiperparâmetros salvos; devolve None se não existirem ou estiverem obsoletos."""
    if not caminho_json.is_file():
        return None

    with caminho_json.open("r", encoding="utf-8") as f:
        dados = json.load(f)

    if not isinstance(dados, dict) or not isinstance(dados.get("best_params"), dict):
        raise ValueError(f"Formato inválido em {caminho_json}: esperado {{'best_params': {{...}}, 'meta': {{...}}}}.")

    params = dados["best_params"]
    faltantes = [c for c in CHAVES_HIPERPARAMETROS if c not in params]
    if faltantes:
        raise ValueError(f"{caminho_json} sem chaves obrigatórias: {', '.join(faltantes)}")

    n_salvo = dados.get("meta", {}).get("n_features")
    if n_salvo is not None and int(n_salvo) != int(n_features):
        print(
            f"[AVISO] {caminho_json.name}: salvo com {n_salvo} features, agora são {n_features}. "
            "Hiperparâmetros obsoletos; será feita nova busca."
        )
        return None

    return {c: params[c] for c in CHAVES_HIPERPARAMETROS}


def _salvar_hiperparametros(caminho_json: Path, melhores_params: dict, meta: dict) -> None:
    """Grava de forma atômica (arquivo temporário + replace) para não corromper em caso de interrupção."""
    caminho_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_params": {c: melhores_params[c] for c in CHAVES_HIPERPARAMETROS if c in melhores_params},
        "meta": meta,
    }
    tmp = caminho_json.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
        f.write("\n")
    os.replace(tmp, caminho_json)


def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Tipo não serializável: {type(obj)}")


# ----------------------------------------------------------------------------
# Datasets e features
# ----------------------------------------------------------------------------
def _carregar_modulo_pre_processamento():
    """Carrega codes/pre_processing.py de forma resiliente."""
    for nome_modulo in ("codes.pre_processing", "pre_processing"):
        try:
            return importlib.import_module(nome_modulo)
        except ModuleNotFoundError:
            continue
    raise ModuleNotFoundError(
        "Não foi possível importar 'pre_processing.py'. Verifique se o arquivo existe em codes/pre_processing.py."
    )


def _listar_imagens_dataset(spec: DatasetSpec, project_root: Path) -> pd.DataFrame:
    """Lista imagens de um dataset a partir de suas subpastas explícitas."""
    data_dir = project_root / spec.data_rel_dir
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Diretório do dataset '{spec.nome}' não encontrado: {data_dir}")

    registros: list[dict] = []
    for subpasta, alvo in spec.subpastas_rotulos:
        pasta = data_dir / subpasta
        if not pasta.is_dir():
            raise FileNotFoundError(
                f"Subpasta '{subpasta}' não encontrada para o dataset '{spec.nome}': {pasta}"
            )
        for arq in sorted(pasta.rglob("*")):
            if arq.is_file() and arq.suffix.lower() in EXTENSOES_IMAGEM:
                registros.append({
                    "image_id": arq.name,
                    "caminho_imagem": str(arq),
                    "label": subpasta,
                    "alvo_splicing": alvo,
                })

    if not registros:
        raise ValueError(f"Nenhuma imagem encontrada para o dataset '{spec.nome}' em {data_dir}.")

    df_imagens = pd.DataFrame(registros)
    if df_imagens.duplicated(subset=["image_id", "label"]).any():
        raise ValueError(f"Há nomes de imagem duplicados dentro de um rótulo no dataset '{spec.nome}'.")
    return df_imagens


def _garantir_features_dataset(
    spec: DatasetSpec,
    project_root: Path,
    reprocessar: bool = False,
) -> pd.DataFrame:
    """Carrega o CSV de features do dataset ou o gera via pre_processing.py."""
    caminho_csv = project_root / spec.features_rel_csv

    if caminho_csv.is_file() and not reprocessar:
        df = pd.read_csv(caminho_csv)
    else:
        pre_mod = _carregar_modulo_pre_processamento()
        print(f"[Pré-processamento | {spec.nome}] Gerando features em: {caminho_csv}")

        if spec.nome == "columbia":
            if not hasattr(pre_mod, "rodar_pre_processamento_columbia"):
                raise NotImplementedError(
                    "Função 'rodar_pre_processamento_columbia' não encontrada em pre_processing.py."
                )
            df = pre_mod.rodar_pre_processamento_columbia(
                data_dir=project_root / spec.data_rel_dir,
                features_dir=caminho_csv.parent,
            )
            if not isinstance(df, pd.DataFrame) or df.empty:
                raise ValueError(f"Pré-processamento de '{spec.nome}' não retornou dados.")
            if not caminho_csv.is_file():
                raise FileNotFoundError(
                    f"Arquivo de features de '{spec.nome}' não foi criado em: {caminho_csv}"
                )
        elif spec.nome == "casia_v1":
            if not hasattr(pre_mod, "rodar_pre_processamento_casia"):
                raise NotImplementedError(
                    "Função 'rodar_pre_processamento_casia' não encontrada em pre_processing.py."
                )
            df_imagens = _listar_imagens_dataset(spec, project_root)
            df = pre_mod.rodar_pre_processamento_casia(
                df_imagens,
                features_dir=caminho_csv.parent,
            )
            if not isinstance(df, pd.DataFrame) or df.empty:
                raise ValueError(f"Pré-processamento de '{spec.nome}' não retornou dados.")
            caminho_csv.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(caminho_csv, index=False)
        else:
            if not hasattr(pre_mod, "rodar_pre_processamento"):
                raise AttributeError("Função 'rodar_pre_processamento' não encontrada em pre_processing.py.")
            pre_mod.rodar_pre_processamento(
                output_csv=caminho_csv,
                salvar_dataset=True,
            )
            if not caminho_csv.is_file():
                raise FileNotFoundError(
                    f"Arquivo de features de '{spec.nome}' não foi criado em: {caminho_csv}"
                )
            df = pd.read_csv(caminho_csv)

    if "label" not in df.columns:
        raise ValueError(f"Coluna 'label' ausente em {caminho_csv}.")

    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip()
    if "image_id" in df.columns:
        df["image_id"] = df["image_id"].astype(str).str.strip()

    alvo_pelo_rotulo = df["label"].map(spec.mapa_alvo)
    if alvo_pelo_rotulo.isna().any():
        raise ValueError(
            f"Rótulos desconhecidos encontrados no dataset '{spec.nome}' em {caminho_csv}."
        )

    if "alvo_splicing" in df.columns:
        # Garante que um 'alvo_splicing' pré-existente concorda com o mapa de rótulos.
        if (pd.to_numeric(df["alvo_splicing"], errors="coerce") != alvo_pelo_rotulo).any():
            raise ValueError(
                f"'alvo_splicing' inconsistente com 'label' no dataset '{spec.nome}' ({caminho_csv})."
            )
    df["alvo_splicing"] = alvo_pelo_rotulo.astype(int)
    return df


_CATEGORIAS_CASIA = "ani|arc|art|cha|nat|pla|sec|txt"
# Au_{categoria}_{4 dígitos}  ->  fonte "{categoria}{4 dígitos}"
_RE_AU_CASIA = re.compile(rf"^Au_({_CATEGORIAS_CASIA})_(\d{{4}})$", re.IGNORECASE)
# Fonte citada dentro do nome de um Sp: {categoria}{4 dígitos}, sem '_' entre eles
_RE_FONTE_CASIA = re.compile(rf"^({_CATEGORIAS_CASIA})(\d{{4}})$", re.IGNORECASE)

MODOS_AGRUPAMENTO = ("auto", "componentes", "primaria")


def _fontes_da_imagem(image_id: object) -> list[str]:
    """Imagens de origem (conteúdo) que compõem uma imagem.

    CASIA:
      * Au_{cat}_{NNNN}                      -> ["catNNNN"]
      * Sp_<...>_<cat1NNNN>_<cat2NNNN>_<...> -> ["cat1NNNN", "cat2NNNN"]  (4º e 5º trechos entre '_')
    Demais nomes (ex.: Columbia): prefixo antes de '_sub_' (ou o nome inteiro).
    """
    nome = str(image_id).strip()
    if Path(nome).suffix.lower() in EXTENSOES_IMAGEM:
        nome = nome[: -len(Path(nome).suffix)]

    m = _RE_AU_CASIA.match(nome)
    if m:
        return [f"{m.group(1).lower()}{m.group(2)}"]

    partes = nome.split("_")
    if partes[0] == "Sp" and len(partes) >= 6:
        fontes = [p.lower() for p in partes[4:6] if _RE_FONTE_CASIA.match(p)]
        if len(fontes) == 2:
            return fontes

    return [nome.split("_sub_")[0]]


def _fontes_por_linha(df: pd.DataFrame) -> list[list[str]]:
    if "image_id" not in df.columns:
        return [[f"linha{i}"] for i in range(len(df))]
    return [_fontes_da_imagem(x) for x in df["image_id"]]


def _componentes_conexas(fontes_por_linha: list[list[str]]) -> list[str]:
    """Une imagens que compartilham qualquer fonte (union-find); devolve a raiz da componente de cada linha."""
    pai: dict[str, str] = {}

    def achar(x: str) -> str:
        pai.setdefault(x, x)
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    for fontes in fontes_por_linha:
        for outra in fontes[1:]:
            ra, rb = achar(fontes[0]), achar(outra)
            if ra != rb:
                pai[rb] = ra
    return [achar(f[0]) for f in fontes_por_linha]


def _resolver_agrupamento(
    df: pd.DataFrame,
    modo: str = "auto",
    max_frac_componente: float = 0.5,
) -> tuple[pd.Series, str, float]:
    """Agrupa por imagem de origem. Devolve (grupos, modo efetivo, fração da maior componente).

    componentes: uma Au e todo Sp que a usa (e, em cadeia, os Sp que compartilham outra fonte) ficam no
        mesmo grupo -> sem vazamento de conteúdo entre folds, mas a cadeia pode formar uma componente gigante.
    primaria: agrupa só pela primeira fonte (4º trecho do nome); resta vazamento pela segunda fonte.
    auto: componentes; se a maior componente passar de `max_frac_componente` das imagens (a CV ficaria
        inviável/desbalanceada), recua para primaria.
    """
    if modo not in MODOS_AGRUPAMENTO:
        raise ValueError(f"Modo de agrupamento inválido: {modo!r}. Opções: {MODOS_AGRUPAMENTO}")
    if "image_id" not in df.columns:
        return pd.Series(np.arange(len(df)).astype(str), index=df.index), modo, 0.0

    fontes = _fontes_por_linha(df)
    primaria = pd.Series([f[0] for f in fontes], index=df.index)
    if modo == "primaria":
        return primaria, "primaria", float(primaria.value_counts().iloc[0] / max(len(primaria), 1))

    raizes = pd.Series(_componentes_conexas(fontes), index=df.index)
    maior = float(raizes.value_counts().iloc[0] / max(len(raizes), 1))
    if modo == "auto" and maior > max_frac_componente:
        return primaria, "primaria", maior
    return raizes, "componentes", maior


def _extrair_grupo_origem(
    df: pd.DataFrame,
    modo: str = "auto",
    max_frac_componente: float = 0.5,
) -> pd.Series:
    """Grupo de origem de cada linha (ver `_resolver_agrupamento`).

    Sem 'image_id', cada linha vira seu próprio grupo.
    """
    return _resolver_agrupamento(df, modo, max_frac_componente)[0]


def _fracao_contaminada(
    fontes: list[list[str]],
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Fração média das imagens de validação com ALGUMA fonte também presente no treino do fold.

    Mede o vazamento de conteúdo que o agrupamento escolhido deixa passar (0 = nenhum).
    """
    fracs = []
    for idx_tr, idx_val in splits:
        fontes_treino = {f for i in idx_tr for f in fontes[i]}
        fracs.append(np.mean([any(f in fontes_treino for f in fontes[i]) for i in idx_val]))
    return float(np.mean(fracs)) if fracs else 0.0


def _contar_sp_sem_fontes(df: pd.DataFrame) -> int:
    """Quantos nomes 'Sp_*' não seguiram o padrão com duas fontes (ficam como grupo próprio)."""
    if "image_id" not in df.columns:
        return 0
    return sum(
        1
        for nome in df["image_id"].astype(str)
        if nome.strip().startswith("Sp_") and len(_fontes_da_imagem(nome)) != 2
    )


# ----------------------------------------------------------------------------
# Matrizes de features
# ----------------------------------------------------------------------------
def _para_numerico(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _preparar_matriz_treino(
    df: pd.DataFrame,
    colunas: list[str],
    extras_excluir: set[str],
    grupos: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Extrai X numérico, y inteiro e grupos de origem para as colunas do cenário."""
    desejadas = [c for c in colunas if c not in extras_excluir]
    ausentes = [c for c in desejadas if c not in df.columns]
    if ausentes:
        print(f"[AVISO] {len(ausentes)} feature(s) do cenário ausentes no CSV de treino: {ausentes}")
    cols_validas = [c for c in desejadas if c in df.columns]
    if not cols_validas:
        raise ValueError("Nenhuma coluna de feature válida disponível para o cenário.")

    X = _para_numerico(df[cols_validas])
    todas_nan = [c for c in X.columns if X[c].isna().all()]
    if todas_nan:
        print(f"[AVISO] Features totalmente NaN no treino (serão descartadas pelo imputer): {todas_nan}")

    if grupos is None:
        grupos = _extrair_grupo_origem(df)
    return X, df["alvo_splicing"].astype(int), grupos


def _preparar_matriz_teste(
    df: pd.DataFrame,
    colunas_treino: list[str],
    grupos: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Alinha o teste exatamente às colunas do treino (ausentes viram NaN e são imputadas)."""
    ausentes = [c for c in colunas_treino if c not in df.columns]
    if ausentes:
        print(f"[AVISO] Features do treino ausentes no teste (imputadas): {ausentes}")
    X = _para_numerico(df.reindex(columns=colunas_treino))
    if grupos is None:
        grupos = _extrair_grupo_origem(df)
    return X, df["alvo_splicing"].astype(int), grupos


# ----------------------------------------------------------------------------
# Validação cruzada, treino e limiar
# ----------------------------------------------------------------------------
def _resolver_splits(
    y: pd.Series,
    grupos: pd.Series,
    n_splits_desejado: int,
    random_state: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    """Gera splits agrupados válidos (as duas classes em treino e validação de cada fold).

    Os splits são materializados em lista, então a busca de hiperparâmetros, o cálculo
    out-of-fold e todos os cenários usam exatamente as mesmas dobras.
    """
    y = pd.Series(np.asarray(y))
    grupos = pd.Series(np.asarray(grupos))
    n_grupos = int(grupos.nunique())
    if n_grupos < 2:
        raise ValueError("São necessários pelo menos 2 grupos de origem para validação cruzada agrupada.")

    X_dummy = np.zeros((len(y), 1))
    max_splits = min(n_splits_desejado, n_grupos)
    for k in range(max_splits, 1, -1):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
        splits = list(cv.split(X_dummy, y, groups=grupos))
        if all(y.iloc[i_tr].nunique() == 2 and y.iloc[i_val].nunique() == 2 for i_tr, i_val in splits):
            return splits, k

    for k in range(max_splits, 1, -1):
        cv = GroupKFold(n_splits=k)
        splits = list(cv.split(X_dummy, y, groups=grupos))
        if all(y.iloc[i_tr].nunique() == 2 and y.iloc[i_val].nunique() == 2 for i_tr, i_val in splits):
            print(f"[AVISO] Folds estratificados indisponíveis; usando GroupKFold com {k} folds válidos.")
            return splits, k

    grupos_por_classe = {
        int(classe): int(grupos[y == classe].nunique())
        for classe in y.unique()
    }
    raise ValueError(
        "Não foi possível criar validação cruzada agrupada com as duas classes em cada fold. "
        f"Grupos por classe: {grupos_por_classe}. Confira se cada classe aparece em pelo menos dois "
        "grupos de origem e revise --agrupamento."
    )


def _construir_scoring() -> dict:
    return {
        "acuracia": "accuracy",
        "precisao": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }


def _tamanho_grade(param_grid: dict[str, list]) -> int:
    return math.prod(len(v) for v in param_grid.values())


def _treinar_modelo_cenario(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    param_grid: dict[str, list],
    random_state: int,
    metrica_busca: str,
    modo_busca: str = "grid",
    n_iter: int = 30,
) -> tuple[Pipeline, dict, float, int]:
    """Busca hiperparâmetros por CV agrupada e devolve o modelo refit em 100% do treino.

    Retorna (modelo, melhores_params, score_cv, n_jobs_externo), onde n_jobs_externo é o
    paralelismo a reutilizar nas etapas seguintes (RF paralelo quando a grade tem 1 combinação).
    """
    scoring = _construir_scoring()
    if metrica_busca not in scoring:
        raise ValueError(f"Métrica de busca inválida: {metrica_busca!r}. Opções: {list(scoring)}")

    n_comb = _tamanho_grade(param_grid)
    # Com uma única combinação, o paralelismo útil está dentro da RF; senão, entre candidatos.
    rf_n_jobs, busca_n_jobs = (-1, 1) if n_comb == 1 else (1, -1)

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(random_state=random_state, n_jobs=rf_n_jobs)),
    ])

    if modo_busca == "random" and n_comb > n_iter:
        busca = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            scoring=scoring,
            refit=metrica_busca,
            cv=splits,
            n_jobs=busca_n_jobs,
            random_state=random_state,
        )
    else:
        busca = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            refit=metrica_busca,
            cv=splits,
            n_jobs=busca_n_jobs,
        )
    busca.fit(X_train, y_train)
    return busca.best_estimator_, busca.best_params_, float(busca.best_score_), busca_n_jobs


def _probabilidades_oof(
    modelo: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_jobs: int,
) -> np.ndarray:
    """Probabilidades out-of-fold no treino (nenhuma linha é predita por modelo que a viu)."""
    proba = cross_val_predict(
        clone(modelo),
        X_train,
        y_train,
        cv=splits,
        method="predict_proba",
        n_jobs=n_jobs,
    )
    return proba[:, 1]


def escolher_limiar_f1(y: np.ndarray, proba: np.ndarray) -> float:
    """Limiar que maximiza o F1 sobre predições out-of-fold (sem usar dados de teste)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return LIMIAR_PADRAO
    prec, rec, thr = precision_recall_curve(y, proba)
    if len(thr) == 0:
        return LIMIAR_PADRAO
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[int(np.argmax(f1))])


# ----------------------------------------------------------------------------
# Métricas
# ----------------------------------------------------------------------------
def _auc_seguro(y: np.ndarray, proba: np.ndarray, funcao) -> float:
    return float(funcao(y, proba)) if len(np.unique(y)) > 1 else float("nan")


def calcular_metricas(y: np.ndarray, proba: np.ndarray, limiar: float) -> dict[str, float]:
    """Métricas dependentes de limiar + métricas independentes de limiar (ROC-AUC, PR-AUC)."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    if np.unique(y).size == 1:
        acuracia_balanceada = float(accuracy_score(y, pred))
        mcc = 0.0
    else:
        acuracia_balanceada = float(balanced_accuracy_score(y, pred))
        mcc = float(matthews_corrcoef(y, pred))
    return {
        "acuracia": float(accuracy_score(y, pred)),
        "acuracia_balanceada": acuracia_balanceada,
        "precisao": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": mcc,
        "roc_auc": _auc_seguro(y, proba, roc_auc_score),
        "pr_auc": _auc_seguro(y, proba, average_precision_score),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_ic(
    y: np.ndarray,
    proba: np.ndarray,
    grupos: np.ndarray,
    limiar_cv: float,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """IC 95% por bootstrap, reamostrando imagens de origem (não linhas) com reposição."""
    if n_boot <= 0:
        return {}
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    codigos, _ = pd.factorize(np.asarray(grupos))
    ordem = np.argsort(codigos, kind="stable")
    cortes = np.flatnonzero(np.diff(codigos[ordem])) + 1
    indices_por_grupo = np.split(ordem, cortes)
    n_g = len(indices_por_grupo)

    rng = np.random.default_rng(seed)
    coletas: dict[str, list[float]] = {"roc_auc": [], "pr_auc": [], "f1": [], "f1_cv": []}
    for _ in range(n_boot):
        sel = rng.integers(0, n_g, n_g)
        idx = np.concatenate([indices_por_grupo[g] for g in sel])
        yb, pb = y[idx], proba[idx]
        if len(np.unique(yb)) < 2:
            continue
        coletas["roc_auc"].append(roc_auc_score(yb, pb))
        coletas["pr_auc"].append(average_precision_score(yb, pb))
        coletas["f1"].append(f1_score(yb, (pb >= LIMIAR_PADRAO).astype(int), zero_division=0))
        coletas["f1_cv"].append(f1_score(yb, (pb >= limiar_cv).astype(int), zero_division=0))

    ic: dict[str, float] = {}
    for nome, valores in coletas.items():
        if valores:
            ic[f"{nome}_ic_inf"] = float(np.percentile(valores, 2.5))
            ic[f"{nome}_ic_sup"] = float(np.percentile(valores, 97.5))
        else:
            ic[f"{nome}_ic_inf"] = ic[f"{nome}_ic_sup"] = float("nan")
    return ic


def classificar_suspeita(
    probabilidades: np.ndarray,
    limiar_medio: float = 0.35,
    limiar_alto: float = 0.65,
) -> list[str]:
    """Classifica probabilidades de splicing em baixa, média ou alta suspeita."""
    niveis: list[str] = []
    for p in probabilidades:
        if p >= limiar_alto:
            niveis.append("alta")
        elif p >= limiar_medio:
            niveis.append("média")
        else:
            niveis.append("baixa")
    return niveis


def _imprimir_distribuicao_suspeita(
    y_real: pd.Series,
    y_proba: np.ndarray,
    titulo: str,
    limiar_medio: float = 0.35,
    limiar_alto: float = 0.65,
) -> None:
    faixas = classificar_suspeita(y_proba, limiar_medio=limiar_medio, limiar_alto=limiar_alto)
    df_suspeita = pd.DataFrame({
        "faixa": pd.Categorical(faixas, categories=["baixa", "média", "alta"], ordered=True),
        "alvo_splicing": np.asarray(y_real),
    })
    tabela_faixas = pd.crosstab(
        df_suspeita["faixa"],
        df_suspeita["alvo_splicing"].map({0: "sem_splice (0)", 1: "com_splice (1)"}),
        margins=True,
        margins_name="Total",
    )
    print(f"\n--- {titulo} (média >= {limiar_medio} | alta >= {limiar_alto}) ---")
    print(tabela_faixas.to_string())


# ----------------------------------------------------------------------------
# Divisão treino/teste (holdout) agrupada por imagem de origem
# ----------------------------------------------------------------------------
EXPERIMENTOS_DISPONIVEIS = ("cruzado", "holdout", "conjunto")
NOME_CONJUNTO = "conjunto"


def dividir_treino_teste(
    y: np.ndarray,
    grupos: np.ndarray,
    frac_teste: float = 0.30,
    random_state: int = 42,
    n_blocos: int = 20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Holdout estratificado por classe e AGRUPADO: nenhum grupo de origem fica em treino e teste.

    Procura combinações dos folds de `StratifiedGroupKFold` que mantenham as duas classes no teste
    e pelo menos dois grupos de cada classe no treino, escolhendo a fração de teste mais próxima da
    pedida. A fração efetiva ainda pode diferir quando há grupos muito grandes.
    """
    if not 0.0 < frac_teste < 1.0:
        raise ValueError("frac_teste deve estar entre 0 e 1 (exclusive).")
    y = np.asarray(y).astype(int)
    grupos = np.asarray(grupos)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError("O holdout agrupado requer exatamente duas classes.")

    n_grupos = len(np.unique(grupos))
    if n_grupos < 2:
        raise ValueError("São necessários pelo menos 2 grupos de origem para dividir treino e teste.")

    menor_classe = int(np.bincount(y).min())  # StratifiedGroupKFold exige n_splits <= membros da menor classe
    if menor_classe < 2:
        raise ValueError("Cada classe precisa de pelo menos 2 amostras para dividir treino e teste.")

    grupos_por_classe = np.array([np.unique(grupos[y == classe]).size for classe in classes])
    if np.any(grupos_por_classe < 3):
        raise ValueError(
            "O holdout agrupado requer pelo menos 3 grupos de origem por classe: "
            "um para teste e dois para a validação cruzada do treino."
        )

    n_blocos = max(2, min(n_blocos, n_grupos, menor_classe))
    X_dummy = np.zeros((len(y), 1))
    melhor_score: tuple[float, float, int] | None = None
    melhor_idx_teste: np.ndarray | None = None
    for k in range(n_blocos, 1, -1):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
        folds = [idx for _, idx in cv.split(X_dummy, y, groups=grupos)]
        k_teste = min(max(1, round(frac_teste * k)), k - 1)
        amostras_por_fold = np.array([
            [np.count_nonzero(y[idx] == classe) for classe in classes]
            for idx in folds
        ])
        grupos_por_fold = np.array([
            [np.unique(grupos[idx][y[idx] == classe]).size for classe in classes]
            for idx in folds
        ])

        for folds_teste in combinations(range(k), k_teste):
            amostras_teste = amostras_por_fold[list(folds_teste)].sum(axis=0)
            grupos_treino = grupos_por_classe - grupos_por_fold[list(folds_teste)].sum(axis=0)
            if np.any(amostras_teste == 0) or np.any(grupos_treino < 2):
                continue

            frac_efetiva = float(amostras_teste.sum() / len(y))
            prevalencia_teste = float(amostras_teste[-1] / amostras_teste.sum())
            score = (
                abs(frac_efetiva - frac_teste),
                abs(prevalencia_teste - float(np.mean(y == classes[-1]))),
                -k,
            )
            if melhor_score is None or score < melhor_score:
                melhor_score = score
                melhor_idx_teste = np.sort(np.concatenate([folds[i] for i in folds_teste]))

    if melhor_idx_teste is None:
        raise ValueError(
            "Não foi possível criar um holdout agrupado com as duas classes no teste e pelo menos "
            "dois grupos de cada classe no treino."
        )

    idx_teste = melhor_idx_teste
    em_teste = np.zeros(len(y), dtype=bool)
    em_teste[idx_teste] = True
    idx_treino = np.flatnonzero(~em_teste)

    return idx_treino, idx_teste, float(len(idx_teste) / len(y))


def purgar_treino_por_fontes(
    fontes: list[list[str]],
    idx_treino: np.ndarray,
    idx_teste: np.ndarray,
) -> np.ndarray:
    """Remove do treino toda imagem que compartilha alguma imagem de origem com o teste."""
    fontes_teste = {f for i in idx_teste for f in fontes[i]}
    mantidas = [i for i in idx_treino if not any(f in fontes_teste for f in fontes[i])]
    return np.asarray(mantidas, dtype=int)


def f1_todos_positivos(prevalencia: float) -> float:
    """F1 do classificador trivial que marca tudo como splicing (referência para ler o F1)."""
    return float(2 * prevalencia / (1 + prevalencia)) if prevalencia > 0 else 0.0


def _sufixo_divisao(frac_teste: float) -> str:
    return f"{round((1 - frac_teste) * 100)}_{round(frac_teste * 100)}"


# ----------------------------------------------------------------------------
# Experimentos
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class _Config:
    """Parâmetros comuns a todos os experimentos."""

    raiz_projeto: Path
    dir_saida: Path
    dir_hiperparametros: Path
    extras_excluir: frozenset
    n_splits: int
    random_state: int
    metrica_busca: str
    rebuscar_hiperparametros: bool
    modo_busca: str
    n_iter: int
    n_boot: int
    limiar_medio: float
    limiar_alto: float
    salvar_modelos: bool
    sem_atalhos: bool


def _slug(txt: str) -> str:
    return re.sub(r"[^0-9A-Za-z+_.-]+", "-", str(txt)).strip("-")


def _salvar_predicoes(
    dir_saida: Path, experimento: str, treino: str, teste: str, cenario: str,
    df_test: pd.DataFrame, y_test: pd.Series, y_proba: np.ndarray, grupos: pd.Series, limiar_cv: float,
) -> Path:
    """Grava a probabilidade prevista de cada imagem de teste (base da análise estatística pareada).

    Um arquivo por (experimento, treino, teste, cenário) em `<saida>/predicoes/`. As linhas seguem a
    ordem do conjunto de teste, que é a mesma em todos os cenários, o que permite comparação pareada.
    """
    pasta = dir_saida / "predicoes"
    pasta.mkdir(parents=True, exist_ok=True)
    ids = df_test["image_id"].to_numpy() if "image_id" in df_test.columns else np.arange(len(df_test))
    caminho = pasta / f"{_slug(experimento)}__{_slug(treino)}__{_slug(teste)}__{_slug(cenario)}.csv"
    pd.DataFrame({
        "experimento": experimento, "dataset_treino": treino, "dataset_teste": teste, "cenario": cenario,
        "image_id": ids, "grupo": grupos.to_numpy(), "y_true": y_test.to_numpy().astype(int),
        "y_proba": y_proba, "limiar_cv": limiar_cv,
    }).to_csv(caminho, index=False)
    return caminho


def _ajustar_e_avaliar(
    cfg: _Config,
    nome_cenario: str,
    cols_cenario: tuple[str, ...],
    df_train: pd.DataFrame,
    grupos_train: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    k_usado: int,
    testes: list[tuple[str, pd.DataFrame, pd.Series]],
    caminho_hp: Path,
    rotulo_treino: str,
    prefixo: dict,
    extras: dict,
    arquivo_modelo: str,
) -> list[dict]:
    """Busca/carrega hiperparâmetros, treina o cenário e avalia em cada conjunto de teste.

    Devolve uma linha de resumo por conjunto de `testes` = [(nome, df, grupos), ...].
    """
    X_train, y_train, _ = _preparar_matriz_treino(
        df=df_train,
        colunas=list(cols_cenario),
        extras_excluir=set(cfg.extras_excluir),
        grupos=grupos_train,
    )
    colunas_treino = list(X_train.columns)

    salvo = None if cfg.rebuscar_hiperparametros else _carregar_hiperparametros(caminho_hp, len(colunas_treino))
    if salvo is not None:
        param_grid = {c: [v] for c, v in salvo.items()}
        print(f"[Hiperparâmetros | {rotulo_treino} | {nome_cenario}] Fixos de: {caminho_hp}")
    else:
        param_grid = dict(GRADE_COMPLETA_HIPERPARAMETROS)
        print(f"[Hiperparâmetros | {rotulo_treino} | {nome_cenario}] Buscando (modo={cfg.modo_busca}).")

    modelo, melhores_params, score_cv, n_jobs_ext = _treinar_modelo_cenario(
        X_train=X_train,
        y_train=y_train,
        splits=splits,
        param_grid=param_grid,
        random_state=cfg.random_state,
        metrica_busca=cfg.metrica_busca,
        modo_busca=cfg.modo_busca,
        n_iter=cfg.n_iter,
    )

    if salvo is None:
        _salvar_hiperparametros(
            caminho_hp,
            melhores_params,
            meta={
                "dataset_treino": rotulo_treino,
                "cenario": nome_cenario,
                "n_features": len(colunas_treino),
                "metrica_busca": cfg.metrica_busca,
                "score_cv": score_cv,
                "n_folds": k_usado,
                "random_state": cfg.random_state,
                "modo_busca": cfg.modo_busca,
            },
        )

    # Limiar escolhido apenas com predições out-of-fold do treino.
    proba_oof = _probabilidades_oof(modelo, X_train, y_train, splits, n_jobs_ext)
    limiar_cv = escolher_limiar_f1(y_train.to_numpy(), proba_oof)
    metricas_oof = calcular_metricas(y_train.to_numpy(), proba_oof, limiar_cv)

    if cfg.salvar_modelos:
        (cfg.dir_saida / "modelos").mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"modelo": modelo, "colunas": colunas_treino, "limiar_cv": limiar_cv},
            cfg.dir_saida / "modelos" / f"{arquivo_modelo}__{nome_cenario}.joblib",
        )

    print(
        f"\n>>> Cenário '{nome_cenario}' | Treino: {rotulo_treino} "
        f"({len(X_train)} imgs, {X_train.shape[1]} features)"
        f"\n  CV interna ({cfg.metrica_busca})={score_cv:.4f} | OOF ROC-AUC={metricas_oof['roc_auc']:.4f} "
        f"| PR-AUC={metricas_oof['pr_auc']:.4f} | limiar_cv={limiar_cv:.3f}"
    )

    linhas: list[dict] = []
    for nome_teste, df_test, grupos_test in testes:
        X_test, y_test, grupos_t = _preparar_matriz_teste(df_test, colunas_treino, grupos=grupos_test)

        y_proba = modelo.predict_proba(X_test)[:, 1]
        m05 = calcular_metricas(y_test.to_numpy(), y_proba, LIMIAR_PADRAO)
        mcv = calcular_metricas(y_test.to_numpy(), y_proba, limiar_cv)
        ic = bootstrap_ic(
            y_test.to_numpy(), y_proba, grupos_t.to_numpy(), limiar_cv, cfg.n_boot, cfg.random_state
        )
        prevalencia = float(y_test.mean())
        _salvar_predicoes(
            cfg.dir_saida, prefixo.get("experimento", "cruzado"), rotulo_treino, nome_teste, nome_cenario,
            df_test, y_test, y_proba, grupos_t, limiar_cv,
        )

        print(
            f"  [Treino: {rotulo_treino} -> Teste: {nome_teste}] "
            f"Acc={m05['acuracia']:.4f} | Prec={m05['precisao']:.4f} | Rec={m05['recall']:.4f} | "
            f"F1={m05['f1']:.4f} (todos positivos: {f1_todos_positivos(prevalencia):.4f}) | "
            f"ROC-AUC={m05['roc_auc']:.4f} | PR-AUC={m05['pr_auc']:.4f} (acaso: {prevalencia:.4f})"
        )
        print(
            f"  Com limiar_cv={limiar_cv:.3f}: Prec={mcv['precisao']:.4f} | "
            f"Rec={mcv['recall']:.4f} | F1={mcv['f1']:.4f}"
        )
        if ic:
            print(
                f"  IC95% ROC-AUC=[{ic['roc_auc_ic_inf']:.3f}, {ic['roc_auc_ic_sup']:.3f}] | "
                f"PR-AUC=[{ic['pr_auc_ic_inf']:.3f}, {ic['pr_auc_ic_sup']:.3f}]"
            )
        print("  Matriz de Confusão (limiar 0.5) [linhas=real (0,1), colunas=previsto (0,1)]:")
        print(confusion_matrix(y_test, (y_proba >= LIMIAR_PADRAO).astype(int), labels=[0, 1]))

        _imprimir_distribuicao_suspeita(
            y_real=y_test,
            y_proba=y_proba,
            titulo=f"Suspeita | Treino={rotulo_treino} -> Teste={nome_teste} ({nome_cenario})",
            limiar_medio=cfg.limiar_medio,
            limiar_alto=cfg.limiar_alto,
        )

        linha: dict = {
            **prefixo,
            "dataset_teste": nome_teste,
            "cenario": nome_cenario,
            "n_features": int(X_train.shape[1]),
            "n_treino": int(len(X_train)),
            "n_teste": int(len(X_test)),
            "prevalencia_teste": prevalencia,
            "f1_todos_positivos": f1_todos_positivos(prevalencia),
            "metrica_busca": cfg.metrica_busca,
            "cv_score_treino": score_cv,
            "oof_roc_auc_treino": metricas_oof["roc_auc"],
            "oof_pr_auc_treino": metricas_oof["pr_auc"],
            "limiar_cv": limiar_cv,
            "sem_atalhos": bool(cfg.sem_atalhos),
            **extras,
        }
        linha.update(m05)
        linha.update({f"{k}_cv": v for k, v in mcv.items() if k not in ("roc_auc", "pr_auc")})
        linha.update(ic)
        linhas.append(linha)
    return linhas


def _imprimir_resumo(titulo: str, df_resumo: pd.DataFrame, colunas: list[str]) -> None:
    colunas = [c for c in colunas if c in df_resumo.columns]
    print(f"\n=== {titulo} ===")
    print(df_resumo[colunas].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def _rodar_cruzado(
    cfg: _Config,
    datasets: dict[str, pd.DataFrame],
    grupos_por_dataset: dict[str, pd.Series],
    modo_por_dataset: dict[str, str],
) -> pd.DataFrame:
    """Treina em 100% de um dataset e testa em 100% dos demais."""
    resumo_linhas: list[dict] = []

    for spec_treino in DATASETS_EXPLICITOS:
        df_train = datasets[spec_treino.nome]
        datasets_teste = [s for s in DATASETS_EXPLICITOS if s.nome != spec_treino.nome]

        y_all = df_train["alvo_splicing"].astype(int)
        grupos_all = grupos_por_dataset[spec_treino.nome]
        # Mesmas dobras para todos os cenários do dataset: comparação entre cenários mais justa.
        splits, k_usado = _resolver_splits(y_all, grupos_all, cfg.n_splits, cfg.random_state)
        contaminacao_cv = _fracao_contaminada(_fontes_por_linha(df_train), splits)

        print(
            f"\n======================================================================"
            f"\nDATASET DE TREINO (100%): {spec_treino.nome} ({len(df_train)} imagens, CV com {k_usado} folds)"
            f"\nDatasets de teste: {[s.nome for s in datasets_teste]}"
            f"\nContaminação de fonte na CV: {contaminacao_cv:.1%} das imagens de validação compartilham "
            f"alguma imagem de origem com o treino do fold"
            f"\n======================================================================"
        )

        testes = [(s.nome, datasets[s.nome], grupos_por_dataset[s.nome]) for s in datasets_teste]
        for nome_cenario, cols_cenario in CENARIOS_FEATURES.items():
            resumo_linhas.extend(_ajustar_e_avaliar(
                cfg=cfg,
                nome_cenario=nome_cenario,
                cols_cenario=cols_cenario,
                df_train=df_train,
                grupos_train=grupos_all,
                splits=splits,
                k_usado=k_usado,
                testes=testes,
                caminho_hp=_caminho_hiperparametros(cfg.dir_hiperparametros, spec_treino.nome, nome_cenario),
                rotulo_treino=spec_treino.nome,
                prefixo={"dataset_treino": spec_treino.nome},
                extras={
                    "agrupamento_treino": modo_por_dataset[spec_treino.nome],
                    "contaminacao_cv": contaminacao_cv,
                },
                arquivo_modelo=spec_treino.nome,
            ))

    df_resumo = pd.DataFrame(resumo_linhas)
    caminho_resumo = cfg.dir_saida / "resumo_cruzado.csv"
    df_resumo.to_csv(caminho_resumo, index=False)
    _imprimir_resumo(
        "Resumo Geral (Treino em 1 Dataset -> Teste nos Demais, 7 Cenários)",
        df_resumo,
        ["dataset_treino", "dataset_teste", "cenario", "n_features", "cv_score_treino", "f1", "f1_cv",
         "roc_auc", "pr_auc"],
    )
    print(f"\n[Saída] Resumo completo salvo em: {caminho_resumo}")
    return df_resumo


def _dividir_datasets(
    cfg: _Config,
    datasets: dict[str, pd.DataFrame],
    grupos_por_dataset: dict[str, pd.Series],
    frac_teste: float,
    purgar_treino: bool,
) -> dict[str, dict]:
    """Divisão treino/teste de cada dataset (a mesma para o holdout e para o experimento conjunto)."""
    divisoes: dict[str, dict] = {}
    for nome, df in datasets.items():
        y = df["alvo_splicing"].to_numpy()
        grupos = grupos_por_dataset[nome].to_numpy()
        idx_tr, idx_te, frac_ef = dividir_treino_teste(y, grupos, frac_teste, cfg.random_state)

        fontes = _fontes_por_linha(df)
        n_antes = len(idx_tr)
        if purgar_treino:
            idx_tr = purgar_treino_por_fontes(fontes, idx_tr, idx_te)
            if len(np.unique(y[idx_tr])) < 2:
                raise ValueError(f"A purga deixou o treino de '{nome}' com uma única classe.")
        contaminacao = _fracao_contaminada(fontes, [(idx_tr, idx_te)])

        print(
            f"[Divisão | {nome}] treino={len(idx_tr)} ({len(idx_tr) / len(df):.1%}) | "
            f"teste={len(idx_te)} ({frac_ef:.1%}; pedido {frac_teste:.0%}) | "
            f"splicing no treino={y[idx_tr].mean():.1%}, no teste={y[idx_te].mean():.1%} | "
            f"contaminação de fonte treino/teste={contaminacao:.1%}"
            + (f" | purgadas do treino={n_antes - len(idx_tr)}" if purgar_treino else "")
        )
        if abs(frac_ef - frac_teste) > 0.05:
            print(
                f"[AVISO | {nome}] fração de teste efetiva ({frac_ef:.1%}) difere da pedida "
                f"({frac_teste:.0%}): há grupos de origem muito grandes."
            )
        if contaminacao > 0.05:
            print(
                f"[AVISO | {nome}] {contaminacao:.1%} das imagens de teste compartilham imagem de origem com o "
                "treino; o desempenho no teste fica otimista. Use --purgar-treino ou --agrupamento componentes."
            )
        divisoes[nome] = {
            "idx_treino": idx_tr,
            "idx_teste": idx_te,
            "frac_teste_efetiva": frac_ef,
            "contaminacao_treino_teste": contaminacao,
        }
    return divisoes


def _subconjunto(df: pd.DataFrame, grupos: pd.Series, idx: np.ndarray) -> tuple[pd.DataFrame, pd.Series]:
    return df.iloc[idx].reset_index(drop=True), pd.Series(grupos.to_numpy()[idx])


def _rodar_holdout(
    cfg: _Config,
    datasets: dict[str, pd.DataFrame],
    grupos_por_dataset: dict[str, pd.Series],
    modo_por_dataset: dict[str, str],
    divisoes: dict[str, dict],
    frac_teste: float,
) -> pd.DataFrame:
    """Para cada dataset: treina na parte de treino e testa na parte de teste do MESMO dataset."""
    sufixo = _sufixo_divisao(frac_teste)
    rotulo = f"holdout_{sufixo}"
    resumo_linhas: list[dict] = []

    for nome, df in datasets.items():
        div = divisoes[nome]
        df_tr, g_tr = _subconjunto(df, grupos_por_dataset[nome], div["idx_treino"])
        df_te, g_te = _subconjunto(df, grupos_por_dataset[nome], div["idx_teste"])

        splits, k_usado = _resolver_splits(df_tr["alvo_splicing"], g_tr, cfg.n_splits, cfg.random_state)
        contaminacao_cv = _fracao_contaminada(_fontes_por_linha(df_tr), splits)

        print(
            f"\n======================================================================"
            f"\nHOLDOUT {sufixo.replace('_', '/')}: {nome} (treino={len(df_tr)}, teste={len(df_te)}, "
            f"CV interna com {k_usado} folds)"
            f"\nContaminação de fonte na CV: {contaminacao_cv:.1%}"
            f"\n======================================================================"
        )
        for nome_cenario, cols_cenario in CENARIOS_FEATURES.items():
            resumo_linhas.extend(_ajustar_e_avaliar(
                cfg=cfg,
                nome_cenario=nome_cenario,
                cols_cenario=cols_cenario,
                df_train=df_tr,
                grupos_train=g_tr,
                splits=splits,
                k_usado=k_usado,
                testes=[(nome, df_te, g_te)],
                caminho_hp=_caminho_hiperparametros(
                    cfg.dir_hiperparametros / f"_{rotulo}", nome, nome_cenario
                ),
                rotulo_treino=f"{nome} ({100 - round(frac_teste * 100)}%)",
                prefixo={"experimento": rotulo, "dataset_treino": nome},
                extras={
                    "agrupamento_treino": modo_por_dataset[nome],
                    "contaminacao_cv": contaminacao_cv,
                    "contaminacao_treino_teste": div["contaminacao_treino_teste"],
                    "frac_teste_efetiva": div["frac_teste_efetiva"],
                },
                arquivo_modelo=f"{rotulo}__{nome}",
            ))

    df_resumo = pd.DataFrame(resumo_linhas)
    caminho_resumo = cfg.dir_saida / f"resumo_{rotulo}.csv"
    df_resumo.to_csv(caminho_resumo, index=False)
    _imprimir_resumo(
        f"Resumo Holdout {sufixo.replace('_', '/')} (treino e teste no mesmo dataset, 7 Cenários)",
        df_resumo,
        ["dataset_treino", "cenario", "n_treino", "n_teste", "cv_score_treino", "f1", "f1_todos_positivos",
         "roc_auc", "pr_auc"],
    )
    print(f"\n[Saída] Resumo do holdout salvo em: {caminho_resumo}")
    return df_resumo


def _empilhar(partes: list[tuple[str, pd.DataFrame, pd.Series]]) -> tuple[pd.DataFrame, pd.Series]:
    """Empilha datasets; os grupos ganham o prefixo do dataset para nunca colidirem entre datasets."""
    dfs, grupos = [], []
    for nome, df, g in partes:
        d = df.copy()
        d["dataset"] = nome
        dfs.append(d)
        grupos.extend(f"{nome}::{x}" for x in g.to_numpy())
    return pd.concat(dfs, ignore_index=True), pd.Series(grupos)


def _rodar_conjunto(
    cfg: _Config,
    datasets: dict[str, pd.DataFrame],
    grupos_por_dataset: dict[str, pd.Series],
    modo_por_dataset: dict[str, str],
    divisoes: dict[str, dict],
    frac_teste: float,
) -> pd.DataFrame:
    """Treina com a UNIÃO das partes de treino e testa na UNIÃO das partes de teste (e em cada uma)."""
    sufixo = _sufixo_divisao(frac_teste)
    rotulo = f"conjunto_{sufixo}"

    partes_tr, partes_te = [], []
    for nome, df in datasets.items():
        df_tr, g_tr = _subconjunto(df, grupos_por_dataset[nome], divisoes[nome]["idx_treino"])
        df_te, g_te = _subconjunto(df, grupos_por_dataset[nome], divisoes[nome]["idx_teste"])
        partes_tr.append((nome, df_tr, g_tr))
        partes_te.append((nome, df_te, g_te))

    df_tr, g_tr = _empilhar(partes_tr)
    df_te, g_te = _empilhar(partes_te)
    splits, k_usado = _resolver_splits(df_tr["alvo_splicing"], g_tr, cfg.n_splits, cfg.random_state)
    contaminacao_cv = _fracao_contaminada(_fontes_por_linha(df_tr), splits)
    nomes = list(datasets)
    rotulo_treino = f"{NOME_CONJUNTO}({'+'.join(nomes)})"

    print(
        f"\n======================================================================"
        f"\nCONJUNTO {sufixo.replace('_', '/')}: treino={len(df_tr)} "
        f"({', '.join(f'{n}={len(d)}' for n, d, _ in partes_tr)}), teste={len(df_te)} "
        f"({', '.join(f'{n}={len(d)}' for n, d, _ in partes_te)}), CV interna com {k_usado} folds"
        f"\nContaminação de fonte na CV: {contaminacao_cv:.1%}"
        f"\n======================================================================"
    )

    testes = [(NOME_CONJUNTO, df_te, g_te)] + [(n, d, g) for n, d, g in partes_te]
    resumo_linhas: list[dict] = []
    for nome_cenario, cols_cenario in CENARIOS_FEATURES.items():
        resumo_linhas.extend(_ajustar_e_avaliar(
            cfg=cfg,
            nome_cenario=nome_cenario,
            cols_cenario=cols_cenario,
            df_train=df_tr,
            grupos_train=g_tr,
            splits=splits,
            k_usado=k_usado,
            testes=testes,
            caminho_hp=_caminho_hiperparametros(
                cfg.dir_hiperparametros / f"_{rotulo}", NOME_CONJUNTO, nome_cenario
            ),
            rotulo_treino=rotulo_treino,
            prefixo={"experimento": rotulo, "dataset_treino": rotulo_treino},
            extras={
                "agrupamento_treino": ";".join(f"{n}={modo_por_dataset[n]}" for n in nomes),
                "contaminacao_cv": contaminacao_cv,
                "contaminacao_treino_teste": float(np.mean(
                    [divisoes[n]["contaminacao_treino_teste"] for n in nomes]
                )),
                "frac_teste_efetiva": float(len(df_te) / (len(df_tr) + len(df_te))),
            },
            arquivo_modelo=rotulo,
        ))

    df_resumo = pd.DataFrame(resumo_linhas)
    caminho_resumo = cfg.dir_saida / f"resumo_{rotulo}.csv"
    df_resumo.to_csv(caminho_resumo, index=False)
    _imprimir_resumo(
        f"Resumo Conjunto {sufixo.replace('_', '/')} (treino conjunto -> teste conjunto e por dataset, 7 Cenários)",
        df_resumo,
        ["dataset_teste", "cenario", "n_treino", "n_teste", "cv_score_treino", "f1", "f1_todos_positivos",
         "roc_auc", "pr_auc"],
    )
    print(f"\n[Saída] Resumo do experimento conjunto salvo em: {caminho_resumo}")
    return df_resumo


def executar_experimentos(
    experimentos: tuple[str, ...] | list[str] = EXPERIMENTOS_DISPONIVEIS,
    n_splits: int = 5,
    random_state: int = 42,
    colunas_excluir: list[str] | None = None,
    sem_atalhos: bool = False,
    metrica_busca: str = "f1",
    reprocessar: bool = False,
    rebuscar_hiperparametros: bool = False,
    modo_busca: str = "grid",
    n_iter: int = 30,
    n_boot: int = 500,
    limiar_medio: float = 0.35,
    limiar_alto: float = 0.65,
    saida_rel_dir: str = "analysis_results/cross_dataset",
    salvar_modelos: bool = True,
    agrupamento: str = "auto",
    max_frac_componente: float = 0.5,
    frac_teste: float = 0.30,
    purgar_treino: bool = False,
    raiz_projeto: Path | None = None,
    dir_hiperparametros: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Executa os experimentos pedidos e devolve {nome: resumo}.

    cruzado : treina em 100% de um dataset e testa em 100% dos demais.
    holdout : em cada dataset, treina em (1-frac_teste) e testa em frac_teste do MESMO dataset.
    conjunto: treina com a união das partes de treino de todos os datasets e testa na união das partes
              de teste (e em cada parte separadamente).
    Todos rodam os 7 cenários de features.
    """
    experimentos = tuple(experimentos)
    invalidos = [e for e in experimentos if e not in EXPERIMENTOS_DISPONIVEIS]
    if invalidos or not experimentos:
        raise ValueError(f"Experimentos inválidos: {invalidos or experimentos}. Opções: {EXPERIMENTOS_DISPONIVEIS}")
    if not 0.0 < frac_teste < 1.0:
        raise ValueError("frac_teste deve estar entre 0 e 1 (exclusive).")

    script_dir = Path(__file__).resolve().parent
    project_root = Path(raiz_projeto) if raiz_projeto is not None else script_dir.parent
    dir_saida = project_root / saida_rel_dir
    dir_saida.mkdir(parents=True, exist_ok=True)

    extras_excluir = {c.strip() for c in (colunas_excluir or []) if c and c.strip()}
    if sem_atalhos:
        extras_excluir |= set(FEATURES_ATALHO_POTENCIAL)

    cfg = _Config(
        raiz_projeto=project_root,
        dir_saida=dir_saida,
        dir_hiperparametros=Path(dir_hiperparametros) if dir_hiperparametros is not None else script_dir / "hyperparams",
        extras_excluir=frozenset(extras_excluir),
        n_splits=n_splits,
        random_state=random_state,
        metrica_busca=metrica_busca,
        rebuscar_hiperparametros=rebuscar_hiperparametros,
        modo_busca=modo_busca,
        n_iter=n_iter,
        n_boot=n_boot,
        limiar_medio=limiar_medio,
        limiar_alto=limiar_alto,
        salvar_modelos=salvar_modelos,
        sem_atalhos=sem_atalhos,
    )

    if len(DATASETS_EXPLICITOS) < 2:
        raise ValueError("É necessário configurar pelo menos 2 datasets em DATASETS_EXPLICITOS.")

    datasets_carregados: dict[str, pd.DataFrame] = {}
    for spec in DATASETS_EXPLICITOS:
        datasets_carregados[spec.nome] = _garantir_features_dataset(
            spec=spec,
            project_root=project_root,
            reprocessar=reprocessar,
        )

    todas_colunas = set().union(*(df.columns for df in datasets_carregados.values()))
    inexistentes = sorted(c for c in extras_excluir if c not in todas_colunas)
    if inexistentes:
        print(f"[AVISO] Colunas em --drop-cols inexistentes em todos os datasets (ignoradas): {inexistentes}")

    # Grupos de origem calculados uma vez por dataset (CV do treino e bootstrap do teste usam os mesmos).
    grupos_por_dataset: dict[str, pd.Series] = {}
    modo_por_dataset: dict[str, str] = {}
    for nome, df_ds in datasets_carregados.items():
        grupos, modo_ef, maior_frac = _resolver_agrupamento(df_ds, agrupamento, max_frac_componente)
        grupos_por_dataset[nome] = grupos
        modo_por_dataset[nome] = modo_ef
        print(
            f"[Agrupamento | {nome}] modo={modo_ef} | {grupos.nunique()} grupos para {len(df_ds)} imagens | "
            f"maior componente por fontes compartilhadas = {maior_frac:.1%}"
        )
        if agrupamento == "auto" and modo_ef == "primaria" and maior_frac > max_frac_componente:
            print(
                f"[AVISO | {nome}] Imagens ligadas por fontes compartilhadas formam uma componente com "
                f"{maior_frac:.1%} do dataset (> {max_frac_componente:.0%}); agrupando apenas pela fonte "
                "primária. A CV interna ainda pode ter vazamento pela segunda fonte (ver contaminação abaixo)."
            )
        n_sp_sem = _contar_sp_sem_fontes(df_ds)
        if n_sp_sem:
            print(f"[AVISO | {nome}] {n_sp_sem} nomes 'Sp_*' não seguem o padrão de duas fontes (grupo próprio).")

    resultados: dict[str, pd.DataFrame] = {}
    if "cruzado" in experimentos:
        resultados["cruzado"] = _rodar_cruzado(cfg, datasets_carregados, grupos_por_dataset, modo_por_dataset)

    if "holdout" in experimentos or "conjunto" in experimentos:
        divisoes = _dividir_datasets(cfg, datasets_carregados, grupos_por_dataset, frac_teste, purgar_treino)
        if "holdout" in experimentos:
            resultados["holdout"] = _rodar_holdout(
                cfg, datasets_carregados, grupos_por_dataset, modo_por_dataset, divisoes, frac_teste
            )
        if "conjunto" in experimentos:
            resultados["conjunto"] = _rodar_conjunto(
                cfg, datasets_carregados, grupos_por_dataset, modo_por_dataset, divisoes, frac_teste
            )
    return resultados


def executar_experimento_cruzado(
    n_splits: int = 5,
    random_state: int = 42,
    colunas_excluir: list[str] | None = None,
    sem_atalhos: bool = False,
    metrica_busca: str = "f1",
    reprocessar: bool = False,
    rebuscar_hiperparametros: bool = False,
    modo_busca: str = "grid",
    n_iter: int = 30,
    n_boot: int = 500,
    limiar_medio: float = 0.35,
    limiar_alto: float = 0.65,
    saida_rel_dir: str = "analysis_results/cross_dataset",
    salvar_modelos: bool = True,
    agrupamento: str = "auto",
    max_frac_componente: float = 0.5,
) -> pd.DataFrame:
    """Para cada dataset e cada um dos 7 cenários, treina em 100% do dataset e testa nos demais."""
    return executar_experimentos(
        experimentos=("cruzado",),
        n_splits=n_splits,
        random_state=random_state,
        colunas_excluir=colunas_excluir,
        sem_atalhos=sem_atalhos,
        metrica_busca=metrica_busca,
        reprocessar=reprocessar,
        rebuscar_hiperparametros=rebuscar_hiperparametros,
        modo_busca=modo_busca,
        n_iter=n_iter,
        n_boot=n_boot,
        limiar_medio=limiar_medio,
        limiar_alto=limiar_alto,
        saida_rel_dir=saida_rel_dir,
        salvar_modelos=salvar_modelos,
        agrupamento=agrupamento,
        max_frac_componente=max_frac_componente,
    )["cruzado"]


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Treina modelos nos 7 cenários de features: teste cruzado entre datasets, holdout "
        "treino/teste por dataset e experimento com dados conjuntos."
    )
    parser.add_argument(
        "--experimentos",
        nargs="+",
        choices=list(EXPERIMENTOS_DISPONIVEIS),
        default=list(EXPERIMENTOS_DISPONIVEIS),
        help="Quais experimentos rodar (padrão: todos).",
    )
    parser.add_argument(
        "--frac-teste",
        type=float,
        default=0.30,
        help="Fração de teste do holdout e do experimento conjunto (padrão 0.30 = divisão 70/30).",
    )
    parser.add_argument(
        "--purgar-treino",
        action="store_true",
        help="Remove do treino do holdout/conjunto as imagens que compartilham imagem de origem com o teste.",
    )
    parser.add_argument("--folds", type=int, default=5, help="Número de folds agrupados na seleção.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória.")
    parser.add_argument(
        "--metrica",
        type=str,
        default="f1",
        choices=list(METRICAS_BUSCA),
        help="Métrica usada no refit da busca de hiperparâmetros.",
    )
    parser.add_argument(
        "--drop-cols",
        nargs="*",
        default=[],
        help="Colunas adicionais a remover das features.",
    )
    parser.add_argument(
        "--sem-atalhos",
        action="store_true",
        help="Remove features potencialmente dependentes de resolução/formato (n_linhas, comp_soma, ...).",
    )
    parser.add_argument(
        "--reprocessar",
        action="store_true",
        help="Força regerar os CSVs de features de todos os datasets.",
    )
    parser.add_argument(
        "--rebuscar-hiperparametros",
        action="store_true",
        help="Ignora codes/hyperparams/<dataset>/<cenario>.json e busca novamente.",
    )
    parser.add_argument(
        "--busca",
        choices=["grid", "random"],
        default="grid",
        help="Tipo de busca quando não há hiperparâmetros salvos.",
    )
    parser.add_argument("--n-iter", type=int, default=30, help="Combinações sorteadas em --busca random.")
    parser.add_argument("--n-boot", type=int, default=500, help="Reamostragens bootstrap para IC (0 desativa).")
    parser.add_argument(
        "--saida",
        type=str,
        default="analysis_results/cross_dataset",
        help="Pasta de saída (relativa à raiz do projeto) para CSV e modelos.",
    )
    salvar_modelos = parser.add_mutually_exclusive_group()
    salvar_modelos.add_argument(
        "--salvar-modelos",
        dest="salvar_modelos",
        action="store_true",
        help="Salva cada modelo treinado (.joblib; comportamento padrão).",
    )
    salvar_modelos.add_argument(
        "--nao-salvar-modelos",
        dest="salvar_modelos",
        action="store_false",
        help="Não salva os modelos treinados.",
    )
    parser.set_defaults(salvar_modelos=True)
    parser.add_argument(
        "--agrupamento",
        choices=list(MODOS_AGRUPAMENTO),
        default="auto",
        help="Como agrupar imagens que compartilham imagem de origem (CASIA: Au_/Sp_). 'componentes' une "
        "toda a cadeia de fontes compartilhadas; 'primaria' usa só a primeira fonte; 'auto' usa "
        "componentes e recua para primaria se a maior componente passar de --max-frac-componente.",
    )
    parser.add_argument(
        "--max-frac-componente",
        type=float,
        default=0.5,
        help="Fração máxima do dataset aceita na maior componente antes do recuo para 'primaria'.",
    )
    parser.add_argument("--limiar-medio", type=float, default=0.35, help="Limiar para faixa média.")
    parser.add_argument("--limiar-alto", type=float, default=0.65, help="Limiar para faixa alta.")
    return parser


if __name__ == "__main__":
    tempo_inicio_total = time.perf_counter()
    try:
        args = _construir_parser().parse_args()

        executar_experimentos(
            experimentos=args.experimentos,
            n_splits=args.folds,
            random_state=args.seed,
            colunas_excluir=args.drop_cols,
            sem_atalhos=args.sem_atalhos,
            metrica_busca=args.metrica,
            reprocessar=args.reprocessar,
            rebuscar_hiperparametros=args.rebuscar_hiperparametros,
            modo_busca=args.busca,
            n_iter=args.n_iter,
            n_boot=args.n_boot,
            limiar_medio=args.limiar_medio,
            limiar_alto=args.limiar_alto,
            saida_rel_dir=args.saida,
            salvar_modelos=args.salvar_modelos,
            agrupamento=args.agrupamento,
            max_frac_componente=args.max_frac_componente,
            frac_teste=args.frac_teste,
            purgar_treino=args.purgar_treino,
        )
    finally:
        print(f"\n[Tempo de execução total] {time.perf_counter() - tempo_inicio_total:.2f}s")