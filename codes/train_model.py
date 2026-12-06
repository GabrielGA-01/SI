import argparse
import importlib
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`",
    category=UserWarning,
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


def _carregar_param_grid_salvo(caminho_json: Path) -> dict[str, list] | None:
    """Carrega melhores hiperparâmetros salvos em JSON e converte em grade fixa."""
    if not caminho_json.is_file():
        return None

    with caminho_json.open("r", encoding="utf-8") as f:
        dados = json.load(f)

    if not isinstance(dados, dict):
        raise ValueError(f"Formato inválido em {caminho_json}: esperado um objeto JSON.")

    faltantes = [chave for chave in CHAVES_HIPERPARAMETROS if chave not in dados]
    if faltantes:
        raise ValueError(
            f"Arquivo de hiperparâmetros {caminho_json} sem chaves obrigatórias: {', '.join(faltantes)}"
        )

    return {chave: [dados[chave]] for chave in CHAVES_HIPERPARAMETROS}


def _salvar_melhores_hiperparametros(caminho_json: Path, melhores_params: dict) -> None:
    """Salva os melhores hiperparâmetros encontrados ao final da execução."""
    caminho_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {chave: melhores_params[chave] for chave in CHAVES_HIPERPARAMETROS if chave in melhores_params}
    with caminho_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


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


def _garantir_features_columbia(
    caminho_csv: Path,
    reprocessar: bool = False,
) -> Path:
    """Usa o CSV existente do Columbia ou chama rodar_pre_processamento() sem argumentos incompatíveis."""
    if caminho_csv.is_file() and not reprocessar:
        return caminho_csv

    pre_mod = _carregar_modulo_pre_processamento()
    print(f"[Pré-processamento | Columbia] Gerando/atualizando features para: {caminho_csv}")

    if not hasattr(pre_mod, "rodar_pre_processamento"):
        raise AttributeError(
            "Função 'rodar_pre_processamento' não encontrada em pre_processing.py."
        )

    pre_mod.rodar_pre_processamento(
        output_csv=caminho_csv,
        salvar_dataset=True,
    )

    if not caminho_csv.is_file():
        raise FileNotFoundError(
            f"O pré-processamento foi executado, mas o arquivo de features não foi encontrado em: {caminho_csv}"
        )
    return caminho_csv


def _garantir_features_casia(
    casia_dir: Path,
    caminho_features_casia: Path,
    colunas_features_esperadas: list[str],
    reprocessar: bool = False,
) -> pd.DataFrame:
    """Carrega ou extrai features CASIA e valida cobertura, rótulos e esquema."""
    df_imagens = _listar_imagens_casia(casia_dir)
    if caminho_features_casia.is_file() and not reprocessar:
        df_feat = pd.read_csv(caminho_features_casia)
    else:
        pre_mod = _carregar_modulo_pre_processamento()
        if not hasattr(pre_mod, "rodar_pre_processamento_casia"):
            raise NotImplementedError(
                "Função 'rodar_pre_processamento_casia' não encontrada em pre_processing.py."
            )
        print(
            f"[Pré-processamento | CASIA V1] Gerando features para "
            f"{len(df_imagens)} imagens (Au={(df_imagens['alvo_splicing'] == 0).sum()}, "
            f"Sp={(df_imagens['alvo_splicing'] == 1).sum()})."
        )
        df_feat = pre_mod.rodar_pre_processamento_casia(
            df_imagens,
            features_dir=caminho_features_casia.parent,
        )
        if not isinstance(df_feat, pd.DataFrame) or df_feat.empty:
            raise ValueError("O pré-processamento do CASIA não retornou um DataFrame com dados.")

    colunas_obrigatorias = {"image_id", "label", "alvo_splicing"} | set(colunas_features_esperadas)
    faltantes = sorted(colunas_obrigatorias - set(df_feat.columns))
    if faltantes:
        raise ValueError(
            "O CSV de features do CASIA não contém as colunas exigidas pelo modelo "
            f"({len(faltantes)} ausentes, ex.: {faltantes[:5]})."
        )

    df_feat = df_feat.copy()
    for col in ("image_id", "label"):
        df_feat[col] = df_feat[col].astype(str).str.strip()
    if df_feat.duplicated(subset=["image_id", "label"]).any():
        raise ValueError("O CSV de features do CASIA contém imagens duplicadas.")

    esperados = set(zip(df_imagens["image_id"], df_imagens["label"]))
    encontrados = set(zip(df_feat["image_id"], df_feat["label"]))
    faltantes_imagens = esperados - encontrados
    extras_imagens = encontrados - esperados
    if faltantes_imagens or extras_imagens:
        raise ValueError(
            "O CSV de features do CASIA não corresponde ao manifesto atual: "
            f"{len(faltantes_imagens)} imagens ausentes, {len(extras_imagens)} inesperadas."
        )

    alvo = pd.to_numeric(df_feat["alvo_splicing"], errors="coerce")
    alvo_esperado = df_feat["label"].map({"Au": 0, "Sp": 1})
    if (
        alvo.isna().any()
        or alvo_esperado.isna().any()
        or not np.array_equal(alvo.to_numpy(dtype=float), alvo_esperado.to_numpy(dtype=float))
    ):
        raise ValueError("Os alvos do CASIA devem corresponder aos rótulos Au=0 e Sp=1.")

    if not (caminho_features_casia.is_file() and not reprocessar):
        caminho_features_casia.parent.mkdir(parents=True, exist_ok=True)
        df_feat.to_csv(caminho_features_casia, index=False)
    return df_feat


def _listar_imagens_casia(casia_dir: Path) -> pd.DataFrame:
    """Lista imagens de data/Casia_V1/Au (0) e data/Casia_V1/Sp (1)."""
    if not casia_dir.is_dir():
        raise FileNotFoundError(f"Diretório do CASIA V1 não encontrado: {casia_dir}")

    extensoes = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    registros: list[dict] = []

    for subpasta, alvo in (("Au", 0), ("Sp", 1)):
        pasta = casia_dir / subpasta
        if not pasta.is_dir():
            raise FileNotFoundError(f"Subpasta obrigatória não encontrada em CASIA V1: {pasta}")
        for arq in sorted(pasta.rglob("*")):
            if arq.is_file() and arq.suffix.lower() in extensoes:
                registros.append({
                    "image_id": arq.name,
                    "caminho_imagem": str(arq),
                    "label": subpasta,
                    "alvo_splicing": alvo,
                })

    if not registros:
        raise ValueError(f"Nenhuma imagem válida encontrada em {casia_dir}/Au ou {casia_dir}/Sp.")

    df_imagens = pd.DataFrame(registros)
    if df_imagens["label"].nunique() != 2:
        raise ValueError("O CASIA V1 precisa conter imagens nas duas classes, Au e Sp.")
    if df_imagens.duplicated(subset=["image_id", "label"]).any():
        raise ValueError("Há nomes de imagem duplicados dentro de Au ou Sp no CASIA V1.")

    return df_imagens


def _extrair_grupo_origem(df: pd.DataFrame) -> pd.Series:
    """Agrupa subimagens pela imagem de origem (prefixo antes de '_sub_')."""
    if "image_id" not in df.columns:
        return pd.Series(np.arange(len(df)), index=df.index, dtype=str)
    return df["image_id"].astype(str).str.strip().str.split("_sub_").str[0]


def _dividir_treino_teste_agrupado(
    X: pd.DataFrame,
    y: pd.Series,
    grupos: pd.Series,
    test_size: float = 0.30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Divide treino e teste mantendo grupos de origem inteiros e balanceando classes."""
    melhor_split = None
    melhor_diferenca = np.inf
    alvo_positivos = float(y.mean())

    gss = GroupShuffleSplit(n_splits=50, test_size=test_size, random_state=random_state)
    for idx_train, idx_test in gss.split(X, y, groups=grupos):
        y_te = y.iloc[idx_test]
        if y_te.nunique() < 2 or y.iloc[idx_train].nunique() < 2:
            continue
        dif_prop = abs(float(y_te.mean()) - alvo_positivos) + abs(
            (len(idx_test) / len(X)) - test_size
        )
        if dif_prop < melhor_diferenca:
            melhor_diferenca = dif_prop
            melhor_split = (idx_train, idx_test)

    if melhor_split is None:
        raise ValueError(
            "Não foi possível criar uma divisão agrupada de treino/teste com ambas as classes "
            "nos dois conjuntos. Ajuste test_size, random_state ou a distribuição dos grupos."
        )

    idx_train, idx_test = melhor_split
    return (
        X.iloc[idx_train],
        X.iloc[idx_test],
        y.iloc[idx_train],
        y.iloc[idx_test],
        grupos.iloc[idx_train],
        grupos.iloc[idx_test],
    )


def _resolver_cv_agrupado_valido(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    grupos_train: pd.Series,
    n_splits_desejado: int,
    random_state: int,
) -> tuple[StratifiedGroupKFold, int]:
    """Garante que todos os folds de validação contenham ambas as classes."""
    max_splits = min(n_splits_desejado, int(grupos_train.nunique()))
    for k in range(max_splits, 1, -1):
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=random_state)
        folds_validos = True
        for _, idx_val in cv.split(X_train, y_train, groups=grupos_train):
            if y_train.iloc[idx_val].nunique() < 2:
                folds_validos = False
                break
        if folds_validos:
            if k < n_splits_desejado:
                print(
                    f"Aviso: com {n_splits_desejado} folds havia fold com classe única; "
                    f"ajustado automaticamente para {k} folds válidos."
                )
            return cv, k

    raise ValueError(
        "Não foi possível formar folds agrupados com ambas as classes (0 e 1) em todas as validações. "
        "Verifique a distribuição das classes entre os grupos de origem ou ajuste --seed."
    )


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
    print(f"\n=== {titulo} (média >= {limiar_medio} | alta >= {limiar_alto}) ===")
    print(tabela_faixas.to_string())


def avaliar_em_casia_v1(
    modelo_treinado: Pipeline,
    colunas_features: list[str],
    casia_dir: Path,
    caminho_features_casia: Path,
    reprocessar: bool = False,
    limiar_medio: float = 0.35,
    limiar_alto: float = 0.65,
) -> None:
    """Prepara dados do CASIA V1 (Au/ e Sp/) e avalia o modelo já treinado no Columbia."""
    df_casia = _garantir_features_casia(
        casia_dir=casia_dir,
        caminho_features_casia=caminho_features_casia,
        colunas_features_esperadas=colunas_features,
        reprocessar=reprocessar,
    )

    if "alvo_splicing" not in df_casia.columns:
        raise ValueError("Coluna 'alvo_splicing' não encontrada nos dados do CASIA V1.")

    ausentes = [c for c in colunas_features if c not in df_casia.columns]
    if ausentes:
        raise ValueError(
            f"O dataset CASIA não contém {len(ausentes)} features esperadas pelo modelo "
            f"(ex.: {ausentes[:5]})."
        )

    X_casia = (
        df_casia[colunas_features]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    y_casia = df_casia["alvo_splicing"].astype(int)

    y_pred = modelo_treinado.predict(X_casia)
    y_proba = modelo_treinado.predict_proba(X_casia)[:, 1]

    print(f"\n=== Avaliação Externa no CASIA V1 ({len(X_casia)} imagens: Au=0, Sp=1) ===")
    print(f"Acurácia : {accuracy_score(y_casia, y_pred):.4f}")
    print(f"Precisão : {precision_score(y_casia, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_casia, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_casia, y_pred, zero_division=0):.4f}")
    if y_casia.nunique() > 1:
        print(f"ROC-AUC  : {roc_auc_score(y_casia, y_proba):.4f}")

    print("\nMatriz de Confusão [linhas = real (0=Au, 1=Sp), colunas = previsto]:")
    print(confusion_matrix(y_casia, y_pred))

    _imprimir_distribuicao_suspeita(
        y_real=y_casia,
        y_proba=y_proba,
        titulo="Distribuição de Suspeita no CASIA V1",
        limiar_medio=limiar_medio,
        limiar_alto=limiar_alto,
    )


def avaliar_random_forest(
    dataset_path: Path | None = None,
    casia_dir: Path | None = None,
    casia_features_path: Path | None = None,
    n_splits: int = 4,
    test_size: float = 0.30,
    random_state: int = 42,
    colunas_excluir: list[str] | None = None,
    metrica_busca: str = "f1",
    reprocessar: bool = False,
    rebuscar_hiperparametros: bool = False,
    avaliar_casia: bool = True,
    limiar_medio: float = 0.35,
    limiar_alto: float = 0.65,
) -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    caminho_csv_columbia = (
        Path(dataset_path)
        if dataset_path is not None
        else project_root / "analysis_results" / "features" / "columbia" / "dataset_features.csv"
    )
    pasta_casia = (
        Path(casia_dir)
        if casia_dir is not None
        else project_root / "data" / "Casia_V1"
    )
    caminho_csv_casia = (
        Path(casia_features_path)
        if casia_features_path is not None
        else project_root / "analysis_results" / "features" / "casia_v1" / "dataset_features.csv"
    )

    caminho_csv_columbia = _garantir_features_columbia(
        caminho_csv=caminho_csv_columbia,
        reprocessar=reprocessar,
    )

    df = pd.read_csv(caminho_csv_columbia)
    if "alvo_splicing" not in df.columns:
        raise ValueError("Coluna 'alvo_splicing' não encontrada no dataset do Columbia.")

    extras_excluidos = {c.strip() for c in (colunas_excluir or []) if c and c.strip()}
    colunas_ignorar = {"image_id", "label", "alvo_splicing"} | extras_excluidos

    ausentes = sorted(col for col in extras_excluidos if col not in df.columns)
    if ausentes:
        print(f"Aviso: colunas solicitadas em --drop-cols não encontradas no CSV: {', '.join(ausentes)}")

    colunas_features = [c for c in df.columns if c not in colunas_ignorar]
    if not colunas_features:
        raise ValueError("Nenhuma coluna de feature restou após aplicar as exclusões.")

    X = df[colunas_features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    y = df["alvo_splicing"].astype(int)
    grupos = _extrair_grupo_origem(df)

    X_train, X_test, y_train, y_test, grupos_train, grupos_test = _dividir_treino_teste_agrupado(
        X=X,
        y=y,
        grupos=grupos,
        test_size=test_size,
        random_state=random_state,
    )

    sobreposicao = set(grupos_train.unique()) & set(grupos_test.unique())
    print(
        f"Features utilizadas: {len(colunas_features)} "
        f"(removidas extras: {len(extras_excluidos & set(df.columns))})"
    )
    print(
        f"Grupos de origem (Columbia) -> Treino: {grupos_train.nunique()} ({len(X_train)} imgs) | "
        f"Teste: {grupos_test.nunique()} ({len(X_test)} imgs) | "
        f"Sobreposição: {len(sobreposicao)}"
    )

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "rf",
            RandomForestClassifier(
                random_state=random_state,
                n_jobs=1,
            ),
        ),
    ])

    caminho_hyperparams = script_dir / "hyperparams" / "hyperparams.json"
    param_grid_salvo = (
        None if rebuscar_hiperparametros else _carregar_param_grid_salvo(caminho_hyperparams)
    )

    if param_grid_salvo is not None:
        param_grid = param_grid_salvo
        print(f"[Hiperparâmetros] Carregados de: {caminho_hyperparams}")
    else:
        param_grid = dict(GRADE_COMPLETA_HIPERPARAMETROS)
        print("[Hiperparâmetros] Arquivo não encontrado (ou rebusca solicitada); buscando em toda a grade.")

    n_combinacoes = int(np.prod([len(v) for v in param_grid.values()]))
    modo_busca = (
        "avaliação de configuração fixa (1 combinação)"
        if n_combinacoes == 1
        else f"busca em grade ({n_combinacoes} combinações)"
    )

    scoring = {
        "acuracia": "accuracy",
        "precisao": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    refit_key = metrica_busca if metrica_busca in scoring else "f1"

    cv, n_splits_efetivo = _resolver_cv_agrupado_valido(
        X_train=X_train,
        y_train=y_train,
        grupos_train=grupos_train,
        n_splits_desejado=n_splits,
        random_state=random_state,
    )

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit=refit_key,
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
    )

    grid.fit(X_train, y_train, groups=grupos_train)

    _salvar_melhores_hiperparametros(caminho_hyperparams, grid.best_params_)
    print(f"[Hiperparâmetros] Melhores parâmetros salvos em: {caminho_hyperparams}")

    melhor_idx = grid.best_index_
    print(f"\n=== Configuração Selecionada ({modo_busca} | {n_splits_efetivo} folds agrupados | refit={refit_key}) ===")
    for param, valor in grid.best_params_.items():
        print(f"{param:24s}: {valor}")

    print(f"\n=== Desempenho na CV Agrupada - Columbia ({len(X_train)} amostras | {grupos_train.nunique()} grupos) ===")
    for chave_cv, rotulo in [
        ("mean_test_acuracia", "Acurácia"),
        ("mean_test_precisao", "Precisão"),
        ("mean_test_recall", "Recall"),
        ("mean_test_f1", "F1-score"),
        ("mean_test_roc_auc", "ROC-AUC"),
    ]:
        media = grid.cv_results_[chave_cv][melhor_idx]
        std = grid.cv_results_[chave_cv.replace("mean_", "std_")][melhor_idx]
        print(f"{rotulo:10s}: {media:.4f} (+/- {std:.4f})")

    melhor_modelo = grid.best_estimator_
    y_pred = melhor_modelo.predict(X_test)
    y_proba = melhor_modelo.predict_proba(X_test)[:, 1]

    print(f"\n=== Avaliação Final no Teste Agrupado - Columbia ({len(X_test)} amostras | {grupos_test.nunique()} grupos) ===")
    print(f"Acurácia : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precisão : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print("\nMatriz de Confusão [linhas = real (0=auth, 1=splc), colunas = previsto]:")
    print(confusion_matrix(y_test, y_pred))

    _imprimir_distribuicao_suspeita(
        y_real=y_test,
        y_proba=y_proba,
        titulo="Distribuição de Suspeita no Teste - Columbia",
        limiar_medio=limiar_medio,
        limiar_alto=limiar_alto,
    )

    rf_estimator = melhor_modelo.named_steps["rf"]
    importancias = pd.Series(
        rf_estimator.feature_importances_,
        index=colunas_features,
    ).sort_values(ascending=False)

    print("\n=== Top 20 Features Mais Importantes ===")
    for nome_feat, peso in importancias.head(20).items():
        print(f"{nome_feat:28s}: {peso:.4f}")

    if avaliar_casia:
        avaliar_em_casia_v1(
            modelo_treinado=melhor_modelo,
            colunas_features=colunas_features,
            casia_dir=pasta_casia,
            caminho_features_casia=caminho_csv_casia,
            reprocessar=reprocessar,
            limiar_medio=limiar_medio,
            limiar_alto=limiar_alto,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Treina e avalia Random Forest no Columbia e testa no CASIA V1."
    )
    parser.add_argument("--dataset", type=Path, default=None, help="CSV de features do Columbia.")
    parser.add_argument("--casia-dir", type=Path, default=None, help="Diretório raiz do CASIA V1 (com Au/ e Sp/).")
    parser.add_argument("--casia-features", type=Path, default=None, help="CSV de features do CASIA V1.")
    parser.add_argument("--folds", type=int, default=5, help="Número desejado de folds agrupados.")
    parser.add_argument("--test-size", type=float, default=0.30, help="Proporção aproximada do teste agrupado.")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória.")
    parser.add_argument(
        "--metrica",
        type=str,
        default="f1",
        choices=["acuracia", "precisao", "recall", "f1", "roc_auc"],
        help="Métrica usada no refit do GridSearchCV.",
    )
    parser.add_argument(
        "--drop-cols",
        nargs="*",
        default=[],
        help="Colunas adicionais a remover das features.",
    )
    parser.add_argument(
        "--reprocessar",
        action="store_true",
        help="Força rodar o pré-processamento novamente mesmo que os CSVs já existam.",
    )
    parser.add_argument(
        "--rebuscar-hiperparametros",
        action="store_true",
        help="Ignora codes/hyperparams/hyperparams.json existente e executa nova busca em toda a grade.",
    )
    parser.add_argument(
        "--sem-casia",
        action="store_true",
        help="Executa apenas treino e teste no Columbia, sem avaliar no CASIA V1.",
    )
    parser.add_argument("--limiar-medio", type=float, default=0.35, help="Limiar para faixa média.")
    parser.add_argument("--limiar-alto", type=float, default=0.65, help="Limiar para faixa alta.")
    args = parser.parse_args()

    avaliar_random_forest(
        dataset_path=args.dataset,
        casia_dir=args.casia_dir,
        casia_features_path=args.casia_features,
        n_splits=args.folds,
        test_size=args.test_size,
        random_state=args.seed,
        colunas_excluir=args.drop_cols,
        metrica_busca=args.metrica,
        reprocessar=args.reprocessar,
        rebuscar_hiperparametros=args.rebuscar_hiperparametros,
        avaliar_casia=not args.sem_casia,
        limiar_medio=args.limiar_medio,
        limiar_alto=args.limiar_alto,
    )