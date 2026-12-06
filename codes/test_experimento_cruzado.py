import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import experimento_cruzado as ec


def test_sete_cenarios_sem_colunas_duplicadas():
    assert len(ec.CENARIOS_FEATURES) == 7
    for nome, cols in ec.CENARIOS_FEATURES.items():
        assert len(cols) == len(set(cols)), nome
    assert set(ec.CENARIOS_FEATURES["frequencia+geometrica+misto"]) == (
        set(ec.FEATURES_FREQUENCIA) | set(ec.FEATURES_GEOMETRICA) | set(ec.FEATURES_MISTO)
    )


def test_grupo_origem_com_sub():
    df = pd.DataFrame({"image_id": ["a_sub_1.png", "a_sub_2.png", "b.png"]})
    assert ec._extrair_grupo_origem(df).tolist() == ["a", "a", "b.png"]


def test_grupo_origem_sem_image_id():
    df = pd.DataFrame({"x": [1, 2, 3]}, index=[10, 11, 12])
    g = ec._extrair_grupo_origem(df)
    assert g.tolist() == ["0", "1", "2"]
    assert g.index.tolist() == [10, 11, 12]


def test_classificar_suspeita():
    assert ec.classificar_suspeita(np.array([0.1, 0.4, 0.9])) == ["baixa", "média", "alta"]


def test_splits_particionam_e_respeitam_grupos():
    rng = np.random.default_rng(0)
    n = 120
    y = pd.Series(rng.integers(0, 2, n))
    grupos = pd.Series([f"g{i // 2}" for i in range(n)])
    splits, k = ec._resolver_splits(y, grupos, 5, 42)
    assert k == 5
    todos_val = np.concatenate([val for _, val in splits])
    assert sorted(todos_val.tolist()) == list(range(n))
    for tr, val in splits:
        assert not set(grupos.iloc[tr]) & set(grupos.iloc[val])
        assert y.iloc[tr].nunique() == 2 and y.iloc[val].nunique() == 2


def test_limiar_f1_e_classe_unica():
    y = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    assert 0.3 < ec.escolher_limiar_f1(y, proba) <= 0.6
    assert ec.escolher_limiar_f1(np.zeros(5), np.linspace(0, 1, 5)) == ec.LIMIAR_PADRAO


def test_metricas_perfeitas_e_classe_unica():
    m = ec.calcular_metricas(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["f1"] == 1.0 and m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (2, 0, 0, 2)
    m2 = ec.calcular_metricas(np.array([1, 1]), np.array([0.6, 0.7]), 0.5)
    assert np.isnan(m2["roc_auc"])


def test_bootstrap_ic_contem_estimativa_pontual():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 100)
    proba = np.clip(y * 0.3 + rng.normal(0.35, 0.2, 200), 0, 1)
    grupos = np.arange(200).astype(str)
    ic = ec.bootstrap_ic(y, proba, grupos, 0.5, n_boot=200, seed=0)
    ponto = ec.calcular_metricas(y, proba, 0.5)["roc_auc"]
    assert ic["roc_auc_ic_inf"] <= ponto <= ic["roc_auc_ic_sup"]
    assert ec.bootstrap_ic(y, proba, grupos, 0.5, n_boot=0, seed=0) == {}


def test_hiperparametros_ida_e_volta(tmp_path):
    params = {
        "rf__n_estimators": 400,
        "rf__max_depth": 8,
        "rf__min_samples_leaf": 1,
        "rf__min_samples_split": 2,
        "rf__max_features": "sqrt",
        "rf__class_weight": "balanced",
    }
    caminho = ec._caminho_hiperparametros(tmp_path, "columbia", "frequencia+misto")
    assert caminho == tmp_path / "columbia" / "frequencia+misto.json"
    assert ec._carregar_hiperparametros(caminho, 10) is None

    ec._salvar_hiperparametros(caminho, params, meta={"n_features": 10})
    assert ec._carregar_hiperparametros(caminho, 10) == params
    # número de features mudou -> obsoleto
    assert ec._carregar_hiperparametros(caminho, 11) is None
    assert not list(caminho.parent.glob("*.tmp"))


def test_hiperparametros_formato_invalido(tmp_path):
    caminho = tmp_path / "x.json"
    caminho.write_text('{"rf__n_estimators": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        ec._carregar_hiperparametros(caminho, 5)


def test_matriz_teste_alinha_colunas_ausentes():
    df = pd.DataFrame({"a": [1.0, 2.0], "alvo_splicing": [0, 1]})
    X, y, _ = ec._preparar_matriz_teste(df, ["a", "b"])
    assert list(X.columns) == ["a", "b"]
    assert X["b"].isna().all()