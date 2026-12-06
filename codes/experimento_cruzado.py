"""Experimento cruzado entre datasets para detecção de splicing.

Para cada dataset (treino) e cada um dos 7 cenários de features:
  1. busca (ou carrega) os hiperparâmetros daquele par (dataset, cenário);
  2. ajusta o modelo em 100% do dataset de treino;
  3. estima o desempenho interno por CV agrupada (score da busca + predições
     out-of-fold, usadas para escolher um limiar de decisão sem olhar o teste);
  4. avalia nos demais datasets, com IC por bootstrap (reamostrando por imagem
     de origem), e salva tudo em CSV.

Hiperparâmetros são salvos em:
    <pasta do script>/hyperparams/<dataset>/<cenario>.json
"""

import argparse
from dataclasses import dataclass
import importlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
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
    "n_janelas",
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
    "n_janelas",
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

        if spec.nome == "casia_v1":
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


def _extrair_grupo_origem(df: pd.DataFrame) -> pd.Series:
    """Agrupa subimagens pela imagem de origem (prefixo antes de '_sub_').

    Sem 'image_id', cada linha vira seu próprio grupo.
    """
    if "image_id" not in df.columns:
        return pd.Series(np.arange(len(df)).astype(str), index=df.index)
    return df["image_id"].astype(str).str.strip().str.split("_sub_").str[0]


# ----------------------------------------------------------------------------
# Matrizes de features
# ----------------------------------------------------------------------------
def _para_numerico(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _preparar_matriz_treino(
    df: pd.DataFrame,
    colunas: list[str],
    extras_excluir: set[str],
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

    return X, df["alvo_splicing"].astype(int), _extrair_grupo_origem(df)


def _preparar_matriz_teste(
    df: pd.DataFrame,
    colunas_treino: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Alinha o teste exatamente às colunas do treino (ausentes viram NaN e são imputadas)."""
    ausentes = [c for c in colunas_treino if c not in df.columns]
    if ausentes:
        print(f"[AVISO] Features do treino ausentes no teste (imputadas): {ausentes}")
    X = _para_numerico(df.reindex(columns=colunas_treino))
    return X, df["alvo_splicing"].astype(int), _extrair_grupo_origem(df)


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

    print("[AVISO] Não foi possível obter folds estratificados válidos; usando GroupKFold.")
    k = max(2, max_splits)
    return list(GroupKFold(n_splits=k).split(X_dummy, y, groups=grupos)), k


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
    return {
        "acuracia": float(accuracy_score(y, pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y, pred)),
        "precisao": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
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
# Experimento
# ----------------------------------------------------------------------------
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
    salvar_modelos: bool = False,
) -> pd.DataFrame:
    """Para cada dataset e cada um dos 7 cenários, treina em 100% do dataset e testa nos demais."""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    dir_hiperparametros = script_dir / "hyperparams"
    dir_saida = project_root / saida_rel_dir
    dir_saida.mkdir(parents=True, exist_ok=True)

    extras_excluir = {c.strip() for c in (colunas_excluir or []) if c and c.strip()}
    if sem_atalhos:
        extras_excluir |= set(FEATURES_ATALHO_POTENCIAL)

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

    resumo_linhas: list[dict] = []

    for spec_treino in DATASETS_EXPLICITOS:
        df_train = datasets_carregados[spec_treino.nome]
        datasets_teste = [s for s in DATASETS_EXPLICITOS if s.nome != spec_treino.nome]

        y_all = df_train["alvo_splicing"].astype(int)
        grupos_all = _extrair_grupo_origem(df_train)
        # Mesmas dobras para todos os cenários do dataset: comparação entre cenários mais justa.
        splits, k_usado = _resolver_splits(y_all, grupos_all, n_splits, random_state)

        print(
            f"\n======================================================================"
            f"\nDATASET DE TREINO (100%): {spec_treino.nome} ({len(df_train)} imagens, CV com {k_usado} folds)"
            f"\nDatasets de teste: {[s.nome for s in datasets_teste]}"
            f"\n======================================================================"
        )

        for nome_cenario, cols_cenario in CENARIOS_FEATURES.items():
            X_train, y_train, _ = _preparar_matriz_treino(
                df=df_train,
                colunas=list(cols_cenario),
                extras_excluir=extras_excluir,
            )
            colunas_treino = list(X_train.columns)

            caminho_hp = _caminho_hiperparametros(dir_hiperparametros, spec_treino.nome, nome_cenario)
            salvo = None if rebuscar_hiperparametros else _carregar_hiperparametros(caminho_hp, len(colunas_treino))
            if salvo is not None:
                param_grid = {c: [v] for c, v in salvo.items()}
                print(f"[Hiperparâmetros | {spec_treino.nome} | {nome_cenario}] Fixos de: {caminho_hp}")
            else:
                param_grid = dict(GRADE_COMPLETA_HIPERPARAMETROS)
                print(f"[Hiperparâmetros | {spec_treino.nome} | {nome_cenario}] Buscando (modo={modo_busca}).")

            modelo, melhores_params, score_cv, n_jobs_ext = _treinar_modelo_cenario(
                X_train=X_train,
                y_train=y_train,
                splits=splits,
                param_grid=param_grid,
                random_state=random_state,
                metrica_busca=metrica_busca,
                modo_busca=modo_busca,
                n_iter=n_iter,
            )

            if salvo is None:
                _salvar_hiperparametros(
                    caminho_hp,
                    melhores_params,
                    meta={
                        "dataset_treino": spec_treino.nome,
                        "cenario": nome_cenario,
                        "n_features": len(colunas_treino),
                        "metrica_busca": metrica_busca,
                        "score_cv": score_cv,
                        "n_folds": k_usado,
                        "random_state": random_state,
                        "modo_busca": modo_busca,
                    },
                )

            # Limiar escolhido apenas com predições out-of-fold do treino.
            proba_oof = _probabilidades_oof(modelo, X_train, y_train, splits, n_jobs_ext)
            limiar_cv = escolher_limiar_f1(y_train.to_numpy(), proba_oof)
            metricas_oof = calcular_metricas(y_train.to_numpy(), proba_oof, limiar_cv)

            if salvar_modelos:
                (dir_saida / "modelos").mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {"modelo": modelo, "colunas": colunas_treino, "limiar_cv": limiar_cv},
                    dir_saida / "modelos" / f"{spec_treino.nome}__{nome_cenario}.joblib",
                )

            print(
                f"\n>>> Cenário '{nome_cenario}' | Treino: {spec_treino.nome} "
                f"({len(X_train)} imgs, {X_train.shape[1]} features)"
                f"\n  CV interna ({metrica_busca})={score_cv:.4f} | OOF ROC-AUC={metricas_oof['roc_auc']:.4f} "
                f"| PR-AUC={metricas_oof['pr_auc']:.4f} | limiar_cv={limiar_cv:.3f}"
            )

            for spec_teste in datasets_teste:
                df_test = datasets_carregados[spec_teste.nome]
                X_test, y_test, grupos_test = _preparar_matriz_teste(df_test, colunas_treino)

                y_proba = modelo.predict_proba(X_test)[:, 1]
                m05 = calcular_metricas(y_test.to_numpy(), y_proba, LIMIAR_PADRAO)
                mcv = calcular_metricas(y_test.to_numpy(), y_proba, limiar_cv)
                ic = bootstrap_ic(
                    y_test.to_numpy(), y_proba, grupos_test.to_numpy(), limiar_cv, n_boot, random_state
                )

                print(
                    f"  [Treino: {spec_treino.nome} -> Teste: {spec_teste.nome}] "
                    f"Acc={m05['acuracia']:.4f} | Prec={m05['precisao']:.4f} | Rec={m05['recall']:.4f} | "
                    f"F1={m05['f1']:.4f} | ROC-AUC={m05['roc_auc']:.4f} | PR-AUC={m05['pr_auc']:.4f}"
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
                    titulo=f"Suspeita | Treino={spec_treino.nome} -> Teste={spec_teste.nome} ({nome_cenario})",
                    limiar_medio=limiar_medio,
                    limiar_alto=limiar_alto,
                )

                linha: dict = {
                    "dataset_treino": spec_treino.nome,
                    "dataset_teste": spec_teste.nome,
                    "cenario": nome_cenario,
                    "n_features": int(X_train.shape[1]),
                    "n_treino": int(len(X_train)),
                    "n_teste": int(len(X_test)),
                    "metrica_busca": metrica_busca,
                    "cv_score_treino": score_cv,
                    "oof_roc_auc_treino": metricas_oof["roc_auc"],
                    "oof_pr_auc_treino": metricas_oof["pr_auc"],
                    "limiar_cv": limiar_cv,
                    "sem_atalhos": bool(sem_atalhos),
                }
                linha.update(m05)
                linha.update({f"{k}_cv": v for k, v in mcv.items() if k not in ("roc_auc", "pr_auc")})
                linha.update(ic)
                resumo_linhas.append(linha)

    df_resumo = pd.DataFrame(resumo_linhas)
    caminho_resumo = dir_saida / "resumo_cruzado.csv"
    df_resumo.to_csv(caminho_resumo, index=False)

    colunas_print = [
        "dataset_treino", "dataset_teste", "cenario", "n_features",
        "cv_score_treino", "f1", "f1_cv", "roc_auc", "pr_auc",
    ]
    print("\n=== Resumo Geral (Treino em 1 Dataset -> Teste nos Demais, 7 Cenários) ===")
    print(df_resumo[colunas_print].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n[Saída] Resumo completo salvo em: {caminho_resumo}")
    return df_resumo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Treina modelos nos 7 cenários de features em cada dataset e avalia nos demais."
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
        help="Remove features dependentes de resolução/formato (n_janelas, n_linhas, ...).",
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
    parser.add_argument("--salvar-modelos", action="store_true", help="Salva cada modelo treinado (.joblib).")
    parser.add_argument("--limiar-medio", type=float, default=0.35, help="Limiar para faixa média.")
    parser.add_argument("--limiar-alto", type=float, default=0.65, help="Limiar para faixa alta.")
    args = parser.parse_args()

    executar_experimento_cruzado(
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
    )