import argparse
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
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`",
    category=UserWarning,
)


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

    # Tenta múltiplas sementes derivadas do GroupShuffleSplit para aproximar o equilíbrio de classes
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


def avaliar_random_forest(
    dataset_path: Path | None = None,
    n_splits: int = 5,
    test_size: float = 0.30,
    random_state: int = 42,
    colunas_excluir: list[str] | None = None,
    metrica_busca: str = "f1",
) -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    caminho_csv = (
        Path(dataset_path)
        if dataset_path is not None
        else project_root / "analysis_results" / "features" / "dataset_imagens_features.csv"
    )

    if not caminho_csv.is_file():
        raise FileNotFoundError(f"Dataset não encontrado em: {caminho_csv}")

    df = pd.read_csv(caminho_csv)
    if "alvo_splicing" not in df.columns:
        raise ValueError("Coluna 'alvo_splicing' não encontrada no dataset.")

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
        f"Grupos de origem -> Treino: {grupos_train.nunique()} ({len(X_train)} imgs) | "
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

    # Quando cada parâmetro tem 1 valor, o GridSearchCV atua como avaliador/refitter de configuração fixa.
    # Adicione múltiplos valores nas listas abaixo quando quiser buscar entre configurações distintas.
    param_grid = {
        "rf__class_weight": ["balanced"],
        "rf__max_depth": [8],
        "rf__max_features": ["log2"],
        "rf__min_samples_leaf": [1],
        "rf__min_samples_split": [3],
        "rf__n_estimators": [400],
    }

    # param_grid = {
    #     "rf__n_estimators": [400, 500],
    #     "rf__max_depth": [8, 10],
    #     "rf__min_samples_leaf": [1, 2],
    #     "rf__min_samples_split": [2, 3, 4],
    #     "rf__max_features": ["sqrt", "log2"],
    #     "rf__class_weight": ["balanced", "balanced_subsample"],
    # }

    n_combinacoes = int(np.prod([len(v) for v in param_grid.values()]))
    modo_busca = (
        "avaliação de configuração fixa (1 combinação)"
        if n_combinacoes == 1
        else f"busca em grade ({n_combinacoes} combinações)"
    )

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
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

    melhor_idx = grid.best_index_
    print(f"\n=== Configuração Selecionada ({modo_busca} | {n_splits_efetivo} folds agrupados | refit={refit_key}) ===")
    for param, valor in grid.best_params_.items():
        print(f"{param:24s}: {valor}")

    print(f"\n=== Desempenho na CV Agrupada ({len(X_train)} amostras | {grupos_train.nunique()} grupos) ===")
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

    print(f"\n=== Avaliação Final no Teste Agrupado ({len(X_test)} amostras | {grupos_test.nunique()} grupos) ===")
    print(f"Acurácia : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precisão : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_proba):.4f}")
    print("\nMatriz de Confusão [linhas = real (0=auth, 1=splc), colunas = previsto]:")
    print(confusion_matrix(y_test, y_pred))

    faixas_teste = classificar_suspeita(y_proba, limiar_medio=0.35, limiar_alto=0.65)
    df_suspeita = pd.DataFrame({
        "faixa": pd.Categorical(faixas_teste, categories=["baixa", "média", "alta"], ordered=True),
        "alvo_splicing": y_test.values,
    })
    tabela_faixas = pd.crosstab(
        df_suspeita["faixa"],
        df_suspeita["alvo_splicing"].map({0: "sem_splice (0)", 1: "com_splice (1)"}),
        margins=True,
        margins_name="Total",
    )
    print("\n=== Distribuição de Suspeita no Teste (limiares: média >= 0.35 | alta >= 0.65) ===")
    print(tabela_faixas.to_string())

    rf_estimator = melhor_modelo.named_steps["rf"]
    importancias = pd.Series(
        rf_estimator.feature_importances_,
        index=colunas_features,
    ).sort_values(ascending=False)

    print("\n=== Top 20 Features Mais Importantes ===")
    for nome_feat, peso in importancias.head(20).items():
        print(f"{nome_feat:28s}: {peso:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Avalia Random Forest com divisão agrupada por imagem de origem.")
    parser.add_argument("--dataset", type=Path, default=None, help="Caminho para dataset_imagens_features.csv")
    parser.add_argument("--folds", type=int, default=5, help="Número de folds da validação cruzada agrupada")
    parser.add_argument("--test-size", type=float, default=0.30, help="Proporção aproximada do conjunto de teste")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória")
    parser.add_argument(
        "--metrica",
        type=str,
        default="f1",
        choices=["acuracia", "precisao", "recall", "f1", "roc_auc"],
        help="Métrica de referência/refit do GridSearchCV (quando há várias opções, escolhe a melhor).",
    )
    parser.add_argument(
        "--drop-cols",
        nargs="*",
        default=[],
        help="Nomes de colunas adicionais a remover das features.",
    )
    args = parser.parse_args()

    avaliar_random_forest(
        dataset_path=args.dataset,
        n_splits=args.folds,
        test_size=args.test_size,
        random_state=args.seed,
        colunas_excluir=args.drop_cols,
        metrica_busca=args.metrica,
    )