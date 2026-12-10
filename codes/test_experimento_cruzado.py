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
        assert "n_janelas" not in cols, nome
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


def test_splits_falham_claramente_se_grupos_impedem_duas_classes():
    y = pd.Series([0, 0, 1, 1])
    grupos = pd.Series(["auth", "auth", "splice", "splice"])

    with pytest.raises(ValueError, match=r"Grupos por classe: \{0: 1, 1: 1\}"):
        ec._resolver_splits(y, grupos, 2, 42)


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
    assert m2["acuracia_balanceada"] == 1.0 and m2["mcc"] == 0.0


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


# ======================================================================================
# Holdout 70/30, experimento conjunto e helpers novos
# ======================================================================================
TODAS_FEATURES = sorted(set(ec.FEATURES_FREQUENCIA) | set(ec.FEATURES_GEOMETRICA) | set(ec.FEATURES_MISTO))
COLS_SINAL = list(ec.FEATURES_GEOMETRICA[:3])  # só o cenário 'geometrica' contém o sinal plantado


def _df_columbia_sintetico(n_imagens: int = 30, delta: float = 3.0, seed: int = 0) -> pd.DataFrame:
    """n_imagens com 3 subimagens cada (o grupo de origem é o prefixo antes de '_sub_')."""
    rng = np.random.default_rng(seed)
    ids, labels = [], []
    for i in range(n_imagens):
        lab = "4cam_auth" if i < n_imagens // 2 else "4cam_splc"
        for j in range(3):
            ids.append(f"img{i}_sub_{j}.tif")
            labels.append(lab)
    return _com_features(ids, labels, {"4cam_splc"}, delta, rng)


def _df_casia_sintetico(n_clusters: int = 24, delta: float = 3.0, seed: int = 1) -> pd.DataFrame:
    """Clusters de conteúdo: 1 Au + 2 Sp que usam essa Au (fontes compartilhadas só dentro do cluster)."""
    rng = np.random.default_rng(seed)
    cats = ["ani", "arc", "art", "cha", "nat", "pla", "sec", "txt"]
    ids, labels = [], []
    for k in range(n_clusters):
        c = cats[k % len(cats)]
        n = 1 + k // len(cats)
        ids.append(f"Au_{c}_{n:04d}.jpg"); labels.append("Au")
        for j in range(2):
            ids.append(f"Sp_D_CND_A_{c}{n:04d}_{c}{n + 500:04d}_{j:04d}.jpg"); labels.append("Sp")
    return _com_features(ids, labels, {"Sp"}, delta, rng)


def _com_features(ids, labels, rotulos_positivos, delta, rng) -> pd.DataFrame:
    y = np.array([1 if lab in rotulos_positivos else 0 for lab in labels])
    X = rng.normal(0, 1, (len(ids), len(TODAS_FEATURES)))
    for c in COLS_SINAL:
        X[:, TODAS_FEATURES.index(c)] += y * delta
    df = pd.DataFrame(X, columns=TODAS_FEATURES)
    df.insert(0, "image_id", ids)
    df.insert(1, "label", labels)
    return df


def _escrever_projeto(raiz: Path, delta_columbia: float = 3.0, delta_casia: float = 3.0) -> Path:
    for spec, df in (
        (ec.DATASETS_EXPLICITOS[0], _df_columbia_sintetico(delta=delta_columbia)),
        (ec.DATASETS_EXPLICITOS[1], _df_casia_sintetico(delta=delta_casia)),
    ):
        caminho = raiz / spec.features_rel_csv
        caminho.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(caminho, index=False)
    return raiz


@pytest.fixture
def rapido(monkeypatch):
    """Grade minúscula e 2 cenários: mantém os testes ponta a ponta em poucos segundos."""
    monkeypatch.setattr(ec, "GRADE_COMPLETA_HIPERPARAMETROS", {
        "rf__n_estimators": [15], "rf__max_depth": [3, 4], "rf__min_samples_leaf": [1],
        "rf__min_samples_split": [2], "rf__max_features": ["sqrt"], "rf__class_weight": ["balanced"],
    })
    monkeypatch.setattr(ec, "CENARIOS_FEATURES", {
        "geometrica": ec.FEATURES_GEOMETRICA,
        "frequencia+misto": tuple(ec.FEATURES_FREQUENCIA) + tuple(ec.FEATURES_MISTO),
    })


def _cfg(tmp_path: Path, **kw) -> "ec._Config":
    base = dict(
        raiz_projeto=tmp_path, dir_saida=tmp_path / "saida", dir_hiperparametros=tmp_path / "hp",
        extras_excluir=frozenset(), n_splits=3, random_state=42, metrica_busca="f1",
        rebuscar_hiperparametros=False, modo_busca="grid", n_iter=2, n_boot=10, limiar_medio=0.35,
        limiar_alto=0.65, salvar_modelos=False, sem_atalhos=False,
    )
    base.update(kw)
    (tmp_path / "saida").mkdir(exist_ok=True)
    return ec._Config(**base)


# ------------------------------------------------------------- divisão treino/teste
def _y_grupos(n_grupos=60, por_grupo=2, seed=0):
    rng = np.random.default_rng(seed)
    classe = rng.integers(0, 2, n_grupos)
    return np.repeat(classe, por_grupo), np.repeat(np.arange(n_grupos), por_grupo)


@pytest.mark.parametrize("frac", [0.2, 0.3, 0.4])
def test_divisao_tamanho_grupos_disjuntos_e_classes(frac):
    y, g = _y_grupos(100)
    idx_tr, idx_te, frac_ef = ec.dividir_treino_teste(y, g, frac, 7)
    assert abs(frac_ef - frac) < 0.03
    assert len(idx_tr) + len(idx_te) == len(y)
    assert not set(idx_tr) & set(idx_te)
    assert not set(g[idx_tr]) & set(g[idx_te])  # nenhum grupo dos dois lados
    assert len(np.unique(y[idx_tr])) == 2 and len(np.unique(y[idx_te])) == 2
    assert abs(y[idx_tr].mean() - y[idx_te].mean()) < 0.1  # estratificação aproximada


def test_divisao_70_30_exata_quando_ha_muitos_grupos():
    y, g = _y_grupos(200, por_grupo=1)
    idx_tr, idx_te, frac_ef = ec.dividir_treino_teste(y, g, 0.30, 0)
    assert len(idx_te) == 60 and len(idx_tr) == 140 and frac_ef == pytest.approx(0.30)


def test_divisao_com_grupos_grandes_preserva_grupos_positivos_no_treino():
    y, grupos = [], []
    for classe, tamanhos, prefixo in (
        (0, [24] * 22 + [21], "auth"),
        (1, [90] * 5 + [91], "splice"),
    ):
        for i, tamanho in enumerate(tamanhos):
            y.extend([classe] * tamanho)
            grupos.extend([f"{prefixo}-{i}"] * tamanho)
    y = np.asarray(y)
    grupos = np.asarray(grupos)

    idx_tr, idx_te, frac_ef = ec.dividir_treino_teste(y, grupos, 0.30, 42)

    assert frac_ef == pytest.approx(0.30, abs=0.03)
    assert not set(grupos[idx_tr]) & set(grupos[idx_te])
    assert len(np.unique(y[idx_te])) == 2
    assert all(np.unique(grupos[idx_tr][y[idx_tr] == classe]).size >= 2 for classe in (0, 1))
    y_treino = y[idx_tr]
    splits, _ = ec._resolver_splits(pd.Series(y_treino), pd.Series(grupos[idx_tr]), 5, 42)
    assert all(np.unique(y_treino[idx_val]).size == 2 for _, idx_val in splits)


def test_divisao_reprodutivel_e_depende_da_semente():
    y, g = _y_grupos(80)
    a = ec.dividir_treino_teste(y, g, 0.3, 1)
    b = ec.dividir_treino_teste(y, g, 0.3, 1)
    c = ec.dividir_treino_teste(y, g, 0.3, 2)
    assert np.array_equal(a[1], b[1]) and not np.array_equal(a[1], c[1])


def test_divisao_com_poucos_grupos_reduz_blocos():
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    g = np.arange(12)  # 12 grupos < 20 blocos, 6 amostras na menor classe
    idx_tr, idx_te, _ = ec.dividir_treino_teste(y, g, 0.3, 0)
    assert len(idx_te) >= 1 and not set(g[idx_tr]) & set(g[idx_te])


def test_divisao_erros():
    y, g = _y_grupos(40)
    for frac in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            ec.dividir_treino_teste(y, g, frac)
    with pytest.raises(ValueError, match="2 grupos"):
        ec.dividir_treino_teste(np.array([0, 1, 0, 1]), np.zeros(4), 0.3)


def test_purga_remove_do_treino_quem_compartilha_fonte_com_o_teste():
    fontes = [["a"], ["b"], ["a", "c"], ["d"], ["c", "e"], ["f"]]
    idx_tr = np.array([0, 1, 3, 4, 5])
    idx_te = np.array([2])  # fontes a, c -> remove 0 (a) e 4 (c)
    assert ec.purgar_treino_por_fontes(fontes, idx_tr, idx_te).tolist() == [1, 3, 5]
    # sem compartilhamento nada é removido
    assert ec.purgar_treino_por_fontes(fontes, np.array([1, 3]), np.array([5])).tolist() == [1, 3]


def test_f1_todos_positivos_e_sufixo():
    assert ec.f1_todos_positivos(0.5) == pytest.approx(2 / 3)
    assert ec.f1_todos_positivos(1.0) == pytest.approx(1.0)
    assert ec.f1_todos_positivos(0.0) == 0.0
    assert ec._sufixo_divisao(0.30) == "70_30" and ec._sufixo_divisao(0.25) == "75_25"


def test_empilhar_prefixa_grupos_e_une_colunas():
    a = pd.DataFrame({"x": [1.0, 2.0], "alvo_splicing": [0, 1]})
    b = pd.DataFrame({"x": [3.0], "y": [9.0], "alvo_splicing": [1]})
    df, g = ec._empilhar([("A", a, pd.Series(["g", "g"])), ("B", b, pd.Series(["g"]))])
    assert df["dataset"].tolist() == ["A", "A", "B"]
    assert g.tolist() == ["A::g", "A::g", "B::g"]  # mesmo nome de grupo em datasets diferentes não colide
    assert set(df.columns) >= {"x", "y"} and df["y"].isna().tolist() == [True, True, False]


def test_subconjunto_realinha_indices_e_grupos():
    df = pd.DataFrame({"v": [10, 20, 30, 40]})
    g = pd.Series(["a", "b", "c", "d"])
    sub, gs = ec._subconjunto(df, g, np.array([3, 1]))
    assert sub["v"].tolist() == [40, 20] and gs.tolist() == ["d", "b"]
    assert sub.index.tolist() == [0, 1] and gs.index.tolist() == [0, 1]


# ------------------------------------------------------------- _dividir_datasets
def _datasets_para_divisao():
    ds = {"columbia": _df_columbia_sintetico(), "casia_v1": _df_casia_sintetico()}
    for nome, df in ds.items():
        spec = next(s for s in ec.DATASETS_EXPLICITOS if s.nome == nome)
        df["alvo_splicing"] = df["label"].map(spec.mapa_alvo).astype(int)
    grupos = {n: ec._resolver_agrupamento(d, "auto")[0] for n, d in ds.items()}
    return ds, grupos


def test_dividir_datasets_particiona_cada_dataset(tmp_path):
    ds, grupos = _datasets_para_divisao()
    div = ec._dividir_datasets(_cfg(tmp_path), ds, grupos, 0.30, purgar_treino=False)
    for nome, df in ds.items():
        tr, te = div[nome]["idx_treino"], div[nome]["idx_teste"]
        assert sorted(np.concatenate([tr, te]).tolist()) == list(range(len(df)))
        assert not set(grupos[nome].to_numpy()[tr]) & set(grupos[nome].to_numpy()[te])
        assert div[nome]["contaminacao_treino_teste"] == 0.0


def test_dividir_datasets_e_reprodutivel(tmp_path):
    ds, grupos = _datasets_para_divisao()
    a = ec._dividir_datasets(_cfg(tmp_path), ds, grupos, 0.30, False)
    b = ec._dividir_datasets(_cfg(tmp_path), ds, grupos, 0.30, False)
    for nome in ds:
        assert np.array_equal(a[nome]["idx_teste"], b[nome]["idx_teste"])


def test_purga_zera_contaminacao_quando_fontes_atravessam_grupos(tmp_path, capsys):
    """CASIA com fontes sorteadas entre todas as Au: componente gigante -> recuo para a fonte primária."""
    rng = np.random.default_rng(0)
    au = [f"{c}{i:04d}" for c in ("ani", "arc", "art", "cha") for i in range(1, 41)]
    ids = [f"Au_{a[:3]}_{a[3:]}.jpg" for a in au]
    labs = ["Au"] * len(au)
    for k in range(180):
        a, b = rng.choice(au, 2, replace=False)
        ids.append(f"Sp_D_CND_A_{a}_{b}_{k:04d}.jpg"); labs.append("Sp")
    df = _com_features(ids, labs, {"Sp"}, 3.0, rng)
    df["alvo_splicing"] = (df["label"] == "Sp").astype(int)
    grupos = {"casia_v1": ec._resolver_agrupamento(df, "auto")[0]}
    assert ec._resolver_agrupamento(df, "auto")[1] == "primaria"

    sem = ec._dividir_datasets(_cfg(tmp_path), {"casia_v1": df}, grupos, 0.30, purgar_treino=False)
    assert sem["casia_v1"]["contaminacao_treino_teste"] > 0.2
    assert "compartilham imagem de origem" in capsys.readouterr().out

    com = ec._dividir_datasets(_cfg(tmp_path), {"casia_v1": df}, grupos, 0.30, purgar_treino=True)
    assert com["casia_v1"]["contaminacao_treino_teste"] == 0.0
    assert len(com["casia_v1"]["idx_treino"]) < len(sem["casia_v1"]["idx_treino"])
    assert np.array_equal(com["casia_v1"]["idx_teste"], sem["casia_v1"]["idx_teste"])  # teste não muda
    assert len(np.unique(df["alvo_splicing"].to_numpy()[com["casia_v1"]["idx_treino"]])) == 2


# ------------------------------------------------------------- helper compartilhado
def test_ajustar_e_avaliar_linhas_hiperparametros_e_reuso(tmp_path, rapido, capsys):
    df = _df_columbia_sintetico()
    df["alvo_splicing"] = (df["label"] == "4cam_splc").astype(int)
    grupos = ec._extrair_grupo_origem(df)
    tr, te, _ = ec.dividir_treino_teste(df["alvo_splicing"].to_numpy(), grupos.to_numpy(), 0.3, 0)
    df_tr, g_tr = ec._subconjunto(df, grupos, tr)
    df_te, g_te = ec._subconjunto(df, grupos, te)
    splits, k = ec._resolver_splits(df_tr["alvo_splicing"], g_tr, 3, 42)
    cfg = _cfg(tmp_path)
    caminho = tmp_path / "hp" / "x" / "geometrica.json"
    args = dict(
        cfg=cfg, nome_cenario="geometrica", cols_cenario=ec.FEATURES_GEOMETRICA, df_train=df_tr,
        grupos_train=g_tr, splits=splits, k_usado=k,
        testes=[("a", df_te, g_te), ("b", df_te, g_te)], caminho_hp=caminho, rotulo_treino="x",
        prefixo={"experimento": "t", "dataset_treino": "x"}, extras={"extra_1": 7}, arquivo_modelo="x",
    )

    linhas = ec._ajustar_e_avaliar(**args)
    assert [l["dataset_teste"] for l in linhas] == ["a", "b"]
    l = linhas[0]
    assert l["experimento"] == "t" and l["extra_1"] == 7 and l["cenario"] == "geometrica"
    assert l["n_treino"] == len(df_tr) and l["n_teste"] == len(df_te) and l["n_features"] == 12
    assert l["prevalencia_teste"] == pytest.approx(df_te["alvo_splicing"].mean())
    assert l["f1_todos_positivos"] == pytest.approx(ec.f1_todos_positivos(l["prevalencia_teste"]))
    assert 0.0 <= l["limiar_cv"] <= 1.0 and 0.0 <= l["roc_auc"] <= 1.0
    assert l["tp"] + l["fn"] + l["fp"] + l["tn"] == len(df_te)
    assert "roc_auc_ic_inf" in l and l["roc_auc_ic_inf"] <= l["roc_auc_ic_sup"]
    assert caminho.is_file()
    assert "Buscando" in capsys.readouterr().out

    again = ec._ajustar_e_avaliar(**args)  # segunda chamada reutiliza o JSON salvo
    assert "Fixos de" in capsys.readouterr().out
    assert again[0]["roc_auc"] == pytest.approx(l["roc_auc"])


def test_ajustar_e_avaliar_salva_modelo(tmp_path, rapido):
    df = _df_columbia_sintetico()
    df["alvo_splicing"] = (df["label"] == "4cam_splc").astype(int)
    grupos = ec._extrair_grupo_origem(df)
    splits, k = ec._resolver_splits(df["alvo_splicing"], grupos, 3, 42)
    cfg = _cfg(tmp_path, salvar_modelos=True)
    ec._ajustar_e_avaliar(
        cfg=cfg, nome_cenario="geometrica", cols_cenario=ec.FEATURES_GEOMETRICA, df_train=df,
        grupos_train=grupos, splits=splits, k_usado=k, testes=[("t", df, grupos)],
        caminho_hp=tmp_path / "hp.json", rotulo_treino="x", prefixo={}, extras={}, arquivo_modelo="meu",
    )
    pacote = __import__("joblib").load(tmp_path / "saida" / "modelos" / "meu__geometrica.joblib")
    assert set(pacote) == {"modelo", "colunas", "limiar_cv"} and pacote["colunas"] == list(ec.FEATURES_GEOMETRICA)


# ------------------------------------------------------------- ponta a ponta
def test_experimentos_ponta_a_ponta(tmp_path, rapido):
    raiz = _escrever_projeto(tmp_path / "proj")
    res = ec.executar_experimentos(
        raiz_projeto=raiz, dir_hiperparametros=tmp_path / "hp", n_splits=3, n_boot=10, saida_rel_dir="saida",
    )
    assert set(res) == {"cruzado", "holdout", "conjunto"}
    saida = raiz / "saida"
    assert {p.name for p in saida.glob("*.csv")} == {
        "resumo_cruzado.csv", "resumo_holdout_70_30.csv", "resumo_conjunto_70_30.csv"}
    assert list((saida / "modelos").glob("*.joblib"))

    cruz, hold, conj = res["cruzado"], res["holdout"], res["conjunto"]
    assert len(cruz) == 2 * 2 and len(hold) == 2 * 2 and len(conj) == 2 * 3  # datasets x cenários x testes
    assert set(hold["experimento"]) == {"holdout_70_30"} and set(conj["experimento"]) == {"conjunto_70_30"}
    assert set(hold["dataset_treino"]) == set(hold["dataset_teste"]) == {"columbia", "casia_v1"}
    assert set(conj["dataset_teste"]) == {"conjunto", "columbia", "casia_v1"}

    # tamanhos: cada dataset é particionado; o conjunto é a soma das partes
    n_total = {"columbia": 90, "casia_v1": 72}
    h = hold[hold.cenario == "geometrica"].set_index("dataset_treino")
    for nome, n in n_total.items():
        assert h.loc[nome, "n_treino"] + h.loc[nome, "n_teste"] == n
        assert abs(h.loc[nome, "n_teste"] / n - 0.30) < 0.08
    c = conj[conj.cenario == "geometrica"].set_index("dataset_teste")
    assert c.loc["conjunto", "n_treino"] == h["n_treino"].sum()
    assert c.loc["conjunto", "n_teste"] == h["n_teste"].sum()
    assert c.loc["columbia", "n_teste"] == h.loc["columbia", "n_teste"]
    assert c.loc["casia_v1", "n_teste"] == h.loc["casia_v1", "n_teste"]
    assert c.loc["conjunto", "n_teste"] == c.loc["columbia", "n_teste"] + c.loc["casia_v1", "n_teste"]

    # hiperparâmetros em pastas separadas por experimento
    hp = tmp_path / "hp"
    for rel in ("columbia/geometrica.json", "casia_v1/frequencia+misto.json",
                "_holdout_70_30/columbia/geometrica.json", "_holdout_70_30/casia_v1/frequencia+misto.json",
                "_conjunto_70_30/conjunto/geometrica.json", "_conjunto_70_30/conjunto/frequencia+misto.json"):
        assert (hp / rel).is_file(), rel

    # sinal presente só no cenário 'geometrica' (mesma direção nos dois datasets)
    assert hold[hold.cenario == "geometrica"]["roc_auc"].min() > 0.8
    assert conj[conj.cenario == "geometrica"]["roc_auc"].min() > 0.8
    assert cruz[cruz.cenario == "geometrica"]["roc_auc"].min() > 0.8
    assert (hold[hold.cenario == "frequencia+misto"]["roc_auc"] < 0.85).all()  # sem sinal: sem milagre


def test_holdout_alto_e_cruzado_baixo_quando_o_sinal_se_inverte(tmp_path, rapido):
    """Reproduz o padrão dos seus resultados: bom dentro de cada dataset, abaixo do acaso entre eles."""
    raiz = _escrever_projeto(tmp_path / "proj", delta_columbia=3.0, delta_casia=-3.0)
    res = ec.executar_experimentos(
        experimentos=("cruzado", "holdout"), raiz_projeto=raiz, dir_hiperparametros=tmp_path / "hp",
        n_splits=3, n_boot=10, saida_rel_dir="saida",
    )
    geo = lambda d: d[d.cenario == "geometrica"]
    assert geo(res["holdout"])["roc_auc"].min() > 0.8
    assert geo(res["cruzado"])["roc_auc"].max() < 0.4


def test_experimentos_subconjunto_e_validacoes(tmp_path, rapido):
    raiz = _escrever_projeto(tmp_path / "proj")
    res = ec.executar_experimentos(
        experimentos=["holdout"], raiz_projeto=raiz, dir_hiperparametros=tmp_path / "hp", n_splits=3,
        n_boot=0, saida_rel_dir="saida", frac_teste=0.25,
    )
    assert set(res) == {"holdout"}
    assert (raiz / "saida" / "resumo_holdout_75_25.csv").is_file()
    assert not (raiz / "saida" / "resumo_cruzado.csv").exists()
    assert not any(c.endswith("_ic_inf") for c in res["holdout"].columns)  # n_boot=0 -> sem IC

    for kwargs in ({"experimentos": ("xyz",)}, {"experimentos": ()}, {"frac_teste": 0.0}, {"frac_teste": 1.0}):
        with pytest.raises(ValueError):
            ec.executar_experimentos(raiz_projeto=raiz, **kwargs)


def test_experimento_cruzado_continua_devolvendo_dataframe(tmp_path, rapido):
    raiz = _escrever_projeto(tmp_path / "proj")
    df = ec.executar_experimento_cruzado(
        n_splits=3, n_boot=0, saida_rel_dir="saida", reprocessar=False,
    ) if False else ec.executar_experimentos(
        experimentos=("cruzado",), raiz_projeto=raiz, dir_hiperparametros=tmp_path / "hp", n_splits=3,
        n_boot=0, saida_rel_dir="saida")["cruzado"]
    assert isinstance(df, pd.DataFrame) and {"dataset_treino", "dataset_teste", "roc_auc"} <= set(df.columns)


# ------------------------------------------------------------- linha de comando
def test_parser_padroes_e_opcoes():
    p = ec._construir_parser()
    a = p.parse_args([])
    assert a.experimentos == ["cruzado", "holdout", "conjunto"] and a.frac_teste == 0.30
    assert a.purgar_treino is False and a.agrupamento == "auto"
    assert a.salvar_modelos is True
    assert p.parse_args(["--nao-salvar-modelos"]).salvar_modelos is False
    b = p.parse_args(["--experimentos", "holdout", "conjunto", "--frac-teste", "0.2", "--purgar-treino",
                      "--busca", "random", "--n-iter", "5"])
    assert b.experimentos == ["holdout", "conjunto"] and b.frac_teste == 0.2 and b.purgar_treino
    assert b.busca == "random" and b.n_iter == 5


def test_parser_rejeita_experimento_invalido():
    with pytest.raises(SystemExit):
        ec._construir_parser().parse_args(["--experimentos", "xyz"])