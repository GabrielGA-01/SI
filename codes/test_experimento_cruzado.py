import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import experimento_cruzado as ec


def test_gera_analises_columbia_quando_features_nao_existirem(monkeypatch, tmp_path):
    spec = next(ds for ds in ec.DATASETS_EXPLICITOS if ds.nome == "columbia")
    chamadas = {}
    df_gerado = pd.DataFrame({"label": ["4cam_auth"], "ruido_mad_mediana": [1.0]})

    class PreProcessamentoFake:
        @staticmethod
        def rodar_pre_processamento_columbia(**kwargs):
            chamadas.update(kwargs)
            output = kwargs["features_dir"] / "dataset_features.csv"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.touch()
            return df_gerado

    monkeypatch.setattr(ec, "_carregar_modulo_pre_processamento", lambda: PreProcessamentoFake)

    df = ec._garantir_features_dataset(spec, tmp_path)

    assert df["alvo_splicing"].tolist() == [0]
    assert chamadas == {
        "data_dir": tmp_path / spec.data_rel_dir,
        "features_dir": (tmp_path / spec.features_rel_csv).parent,
    }


def test_sete_cenarios_sem_colunas_duplicadas():
    assert len(ec.CENARIOS_FEATURES) == 7
    for nome, cols in ec.CENARIOS_FEATURES.items():
        assert len(cols) == len(set(cols)), nome
    assert set(ec.CENARIOS_FEATURES["frequencia+geometrica+misto"]) == (
        set(ec.FEATURES_FREQUENCIA) | set(ec.FEATURES_GEOMETRICA) | set(ec.FEATURES_MISTO)
    )


def test_grupo_origem_com_sub():
    df = pd.DataFrame({"image_id": ["a_sub_1.png", "a_sub_2.png", "b.png"]})
    assert ec._extrair_grupo_origem(df).tolist() == ["a", "a", "b"]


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


# ----------------------------------------------------------------- agrupamento CASIA
def _sp(a: str, b: str, n: str = "0300") -> str:
    return f"Sp_D_CND_A_{a}_{b}_{n}.jpg"


def test_fontes_da_imagem_casia_e_outros():
    assert ec._fontes_da_imagem("Au_pla_0005.jpg") == ["pla0005"]
    assert ec._fontes_da_imagem("AU_PLA_0005.JPG") == ["pla0005"]
    assert ec._fontes_da_imagem(_sp("pla0005", "ani0097")) == ["pla0005", "ani0097"]
    assert ec._fontes_da_imagem(_sp("Pla0005", "ANI0097")) == ["pla0005", "ani0097"]
    # Sp fora do padrão: vira o próprio nome (grupo próprio)
    assert ec._fontes_da_imagem("Sp_D_CND_A_xxx0005_ani0097_0300.jpg") == ["Sp_D_CND_A_xxx0005_ani0097_0300"]
    assert ec._fontes_da_imagem("Sp_D_CND_A.jpg") == ["Sp_D_CND_A"]
    # Columbia / genérico
    assert ec._fontes_da_imagem("canon_sub_3.tif") == ["canon"]
    assert ec._fontes_da_imagem("sem_sub.png") == ["sem_sub"]


def _df_casia():
    return pd.DataFrame({"image_id": [
        "Au_pla_0005.jpg",                 # 0  \
        "Au_ani_0097.jpg",                 # 1   } mesma componente via os dois Sp abaixo
        _sp("pla0005", "ani0097"),         # 2  /
        _sp("ani0097", "txt0001"),         # 3  /  (cadeia: liga txt0001)
        "Au_txt_0001.jpg",                 # 4  /
        "Au_nat_0002.jpg",                 # 5  isolada
        _sp("nat0002", "arc0003"),         # 6  componente {nat0002, arc0003}
    ]})


def test_componentes_unem_cadeia_de_fontes():
    g, modo, maior = ec._resolver_agrupamento(_df_casia(), "componentes")
    assert modo == "componentes"
    assert g.iloc[[0, 1, 2, 3, 4]].nunique() == 1
    assert g.iloc[[5, 6]].nunique() == 1
    assert g.iloc[0] != g.iloc[5]
    assert maior == pytest.approx(5 / 7)


def test_primaria_usa_so_a_primeira_fonte():
    g, modo, _ = ec._resolver_agrupamento(_df_casia(), "primaria")
    assert modo == "primaria"
    assert g.tolist() == ["pla0005", "ani0097", "pla0005", "ani0097", "txt0001", "nat0002", "nat0002"]


def test_auto_recua_para_primaria_quando_componente_gigante():
    df = _df_casia()
    g, modo, maior = ec._resolver_agrupamento(df, "auto", max_frac_componente=0.5)
    assert modo == "primaria" and maior == pytest.approx(5 / 7)
    g2, modo2, _ = ec._resolver_agrupamento(df, "auto", max_frac_componente=0.9)
    assert modo2 == "componentes"
    # modo explícito nunca recua
    assert ec._resolver_agrupamento(df, "componentes", 0.1)[1] == "componentes"


def test_agrupamento_modo_invalido_e_sem_image_id():
    with pytest.raises(ValueError):
        ec._resolver_agrupamento(_df_casia(), "xyz")
    g, _, _ = ec._resolver_agrupamento(pd.DataFrame({"x": [1, 2]}), "auto")
    assert g.tolist() == ["0", "1"]


def test_columbia_nao_muda_com_o_agrupamento_novo():
    df = pd.DataFrame({"image_id": ["a_sub_1.tif", "a_sub_2.tif", "b_sub_1.tif", "c.tif"]})
    for modo in ec.MODOS_AGRUPAMENTO:
        assert ec._extrair_grupo_origem(df, modo).tolist() == ["a", "a", "b", "c"]


def test_fracao_contaminada_componentes_zero_e_primaria_positiva():
    # 6 Au + 6 Sp; cada Sp usa uma Au "primária" própria e a MESMA Au "secundária" compartilhada
    nomes = [f"Au_pla_{i:04d}.jpg" for i in range(1, 7)]
    nomes += [_sp(f"pla{i:04d}", "ani0001") for i in range(1, 7)]
    nomes += ["Au_ani_0001.jpg"]
    df = pd.DataFrame({"image_id": nomes, "alvo_splicing": [0] * 6 + [1] * 6 + [0]})
    fontes = ec._fontes_por_linha(df)
    y = df["alvo_splicing"]

    # por componentes tudo vira um único grupo: sem folds possíveis -> contaminação não se aplica;
    # com 'primaria' há folds, mas a fonte secundária ani0001 vaza entre eles
    g_prim = ec._extrair_grupo_origem(df, "primaria")
    splits, _ = ec._resolver_splits(y, g_prim, 3, 0)
    assert ec._fracao_contaminada(fontes, splits) > 0.5

    # grupos independentes (sem fonte compartilhada) -> nenhuma contaminação
    nomes2 = [f"Au_pla_{i:04d}.jpg" for i in range(1, 7)] + [_sp(f"pla{i:04d}", f"txt{i:04d}") for i in range(1, 7)]
    df2 = pd.DataFrame({"image_id": nomes2, "alvo_splicing": [0] * 6 + [1] * 6})
    g2 = ec._extrair_grupo_origem(df2, "componentes")
    splits2, _ = ec._resolver_splits(df2["alvo_splicing"], g2, 3, 0)
    assert ec._fracao_contaminada(ec._fontes_por_linha(df2), splits2) == 0.0


def test_folds_por_componentes_nao_compartilham_fontes():
    rng = np.random.default_rng(0)
    nomes, alvo = [], []
    for k in range(30):  # 30 clusters pequenos de conteúdo: 1 Au + 1-2 Sp ligados a ela
        a = f"pla{k:04d}"
        nomes.append(f"Au_pla_{k:04d}.jpg"); alvo.append(0)
        for j in range(int(rng.integers(1, 3))):
            nomes.append(_sp(a, f"txt{k:04d}", f"{j:04d}")); alvo.append(1)
    df = pd.DataFrame({"image_id": nomes, "alvo_splicing": alvo})
    g, modo, maior = ec._resolver_agrupamento(df, "auto")
    assert modo == "componentes" and maior < 0.1
    splits, k = ec._resolver_splits(df["alvo_splicing"], g, 5, 1)
    assert ec._fracao_contaminada(ec._fontes_por_linha(df), splits) == 0.0


def test_contar_sp_sem_fontes():
    df = pd.DataFrame({"image_id": [_sp("pla0005", "ani0097"), "Sp_D_CND_A_xxx_yyy_0001.jpg", "Au_pla_0001.jpg"]})
    assert ec._contar_sp_sem_fontes(df) == 1
    assert ec._contar_sp_sem_fontes(pd.DataFrame({"x": [1]})) == 0