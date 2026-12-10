from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analisar_cenarios as ac


def _dados(n=200, seed=0, sinal=(2.0, 0.0, 0.0)):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    grupos = np.array([f"g{i // 2}" for i in range(n)])
    cols = {}
    for nome, s in zip(("frequencia", "geometrica", "misto"), sinal):
        cols[nome] = rng.normal(0, 1, n) + s * y
    cols["frequencia+geometrica"] = (cols["frequencia"] + cols["geometrica"]) / 2
    return y, grupos, pd.DataFrame(cols)


def test_auc_rapido_bate_com_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300); p = np.round(rng.random(300), 1)  # com empates
    assert ac.auc_roc_rapido(y, p) == pytest.approx(roc_auc_score(y, p))
    assert np.isnan(ac.auc_roc_rapido(np.zeros(5, int), np.arange(5.0)))


def test_holm_monotono_e_limites():
    aj = ac.holm(np.array([0.01, 0.04, 0.03]))
    assert aj.tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert (ac.holm(np.array([0.5, 0.9])) <= 1).all()


def test_constituintes():
    assert ac.constituintes_simples("frequencia") == []
    assert set(ac.constituintes_simples("a+b+c")) == {"a", "b", "c", "a+b", "a+c", "b+c"}


def test_rotulos_exibidos_substituem_misto_sem_alterar_identificadores():
    assert ac._rotulo_cenario("misto") == "bordas e sensores"
    assert ac._rotulo_cenario("frequencia+misto") == "frequencia+bordas e sensores"
    assert ac._rotulo_cenario("frequencia") == "frequencia"


def test_titulos_dos_mapas_identificam_origem_splice_e_metricas():
    assert ac._titulo_mapa_amostra("casia", "Au_nat_0075.jpg", "4cam_auth", "frequencia") == (
        "CASIA v1 - Au_nat_0075.jpg - Sem splicing - Frequência"
    )
    assert ac._titulo_mapa_amostra("columbia", "imagem_splc_01.tif", "4cam_splc", "geometrica") == (
        "Columbia - imagem_splc_01.tif - Com splicing - Geométrica"
    )
    assert ac._titulo_mapa_amostra(
        "columbia", "imagem_auth_01.tif", "4cam_auth", "bordas_e_sensores"
    ) == (
        "Columbia - imagem_auth_01.tif - Sem splicing - Bordas e sensores"
    )

    mapa = np.zeros((20, 300, 3), dtype=np.uint8)
    anotado = ac._adicionar_cabecalho_mapa(
        mapa,
        "Columbia - Com splicing - Bordas e sensores",
        ("Imagem original", "Borda de halo", "PRNU RMS"),
    )
    assert anotado.shape == (84, 300, 3)
    assert np.array_equal(anotado[64:], mapa)
    assert np.any(anotado[:64] != 255)


def test_origem_feature_tex_classifica_analises_e_contexto():
    assert ac._origem_feature_tex("pico_ream_max") == r"Frequ\^encia"
    assert ac._origem_feature_tex("n_segmentos") == r"Geom\'etrica"
    assert ac._origem_feature_tex("n_janelas") == "Bordas e sensores (contexto)"


def test_ajustar_dimensoes_preserva_proporcao_e_preenche_canvas():
    imagem = np.zeros((100, 200, 3), dtype=np.uint8)
    painel = ac._ajustar_dimensoes_painel(imagem, largura_alvo=100, altura_alvo=100)

    assert painel.shape == (100, 100, 3)
    assert np.all(painel[:25] == 255)
    assert np.all(painel[25:75] == 0)
    assert np.all(painel[75:] == 255)


def test_acuracia_com_limiar_padrao_e_rotulo_do_conjunto():
    assert ac._acuracia(np.array([0, 1, 1]), np.array([0.4, 0.6, 0.3])) == pytest.approx(2 / 3)
    assert ac._rotulo_combinacao(
        ("conjunto_70_30", "conjunto(columbia+casia_v1)", "conjunto")
    ) == "conjunto_70_30 | conjunto | conjunto"


def test_bootstrap_detecta_diferenca_real_e_nao_inventa():
    y, g, P = _dados()
    a, p_hold, c = ac.analisar_combinacao(("t", "A", "B"), {"y": y, "grupos": g, "P": P}, "roc_auc", 300, 0)
    par = p_hold.set_index(["cenario_a", "cenario_b"])
    assert par.loc[("frequencia", "geometrica"), "delta"] > 0.2
    assert par.loc[("frequencia", "geometrica"), "p_holm"] < 0.05
    # geometrica e misto são ruído puro: sem diferença
    assert par.loc[("geometrica", "misto"), "p_holm"] > 0.05
    assert (a["ic_inf"] <= a["valor"]).all() and (a["valor"] <= a["ic_sup"]).all()


def test_composto_vs_componente():
    y, g, P = _dados()
    _, _, c = ac.analisar_combinacao(("t", "A", "B"), {"y": y, "grupos": g, "P": P}, "roc_auc", 300, 0)
    r = c.set_index(["composto", "componente"])
    # misturar o sinal com ruído piora frente a 'frequencia'
    assert r.loc[("frequencia+geometrica", "frequencia"), "delta"] < 0
    # e melhora frente ao ruído puro
    assert r.loc[("frequencia+geometrica", "geometrica"), "delta"] > 0.1


def test_bootstrap_e_reprodutivel():
    y, g, P = _dados()
    a = ac.bootstrap_pareado(y, P, g, "roc_auc", 50, 3)[1]
    b = ac.bootstrap_pareado(y, P, g, "roc_auc", 50, 3)[1]
    assert np.array_equal(a, b, equal_nan=True)


def test_friedman_detecta_cenario_melhor():
    rng = np.random.default_rng(0)
    tab = pd.DataFrame({"a": 0.9 + rng.normal(0, .01, 8), "b": 0.7 + rng.normal(0, .01, 8),
                        "c": 0.5 + rng.normal(0, .01, 8)})
    r = ac.analise_entre_combinacoes(tab)
    assert r["friedman"][1] < 0.01 and r["postos_medios"].index[0] == "a"
    assert r["kendall_w"] == pytest.approx(1.0)
    assert r["pares"].set_index(["cenario_a", "cenario_b"]).loc[("a", "b"), "vitorias_a"] == 8


def test_friedman_sem_diferenca():
    rng = np.random.default_rng(1)
    tab = pd.DataFrame(rng.normal(0.7, 0.05, (10, 3)), columns=list("abc"))
    assert ac.analise_entre_combinacoes(tab)["friedman"][1] > 0.05


def test_ponta_a_ponta_com_predicoes_e_modo_resumo(tmp_path, monkeypatch):
    saida = tmp_path / "saida"; (saida / "predicoes").mkdir(parents=True)
    arquivo_tex = tmp_path / "article" / "top_5_features_por_modelo.tex"
    monkeypatch.setattr(ac, "ARQUIVO_TABELA_FEATURES_TEX", arquivo_tex)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    rng_modelo = np.random.default_rng(42)
    nomes_features = [
        "prnu_rms_max", "pico_ream_max", "borda_halo_max", "n_segmentos",
        "z_borda_p95", "z_prnu_corr_anom_mediana",
    ]
    X_modelo = pd.DataFrame(rng_modelo.normal(size=(40, 6)), columns=nomes_features)
    y_modelo = (X_modelo[nomes_features[0]] + X_modelo[nomes_features[1]] > 0).astype(int)
    modelo = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=10, random_state=42)),
    ]).fit(X_modelo, y_modelo)
    import joblib
    modelos = saida / "modelos"; modelos.mkdir()
    joblib.dump(
        {"modelo": modelo, "colunas": list(X_modelo.columns), "limiar_cv": 0.5},
        modelos / "holdout_70_30__d0__misto.joblib",
    )
    joblib.dump(
        {"modelo": modelo, "colunas": list(X_modelo.columns), "limiar_cv": 0.5},
        modelos / "conjunto_70_30__frequencia+geometrica+misto.joblib",
    )

    for k, seed in enumerate((0, 1, 2)):
        y, g, P = _dados(seed=seed)
        for cen in P.columns:
            pd.DataFrame({"experimento": "holdout", "dataset_treino": f"d{k}", "dataset_teste": f"d{k}",
                          "cenario": cen, "image_id": np.arange(len(y)), "grupo": g, "y_true": y,
                          "y_proba": P[cen].to_numpy(), "limiar_cv": .5}
                         ).to_csv(saida / "predicoes" / f"h__d{k}__{cen}.csv", index=False)
    r = ac.analisar(saida, n_boot=50)
    assert r["modo"] == "predicoes" and r["tabela"].shape == (3, 4)
    assert "misto" in r["tabela"].columns
    d = saida / "comparacao_cenarios"
    assert (d / "relatorio_roc_auc.md").is_file()
    assert (d / "tabela_roc_auc.csv").is_file()
    assert (d / "mapa_acuracia.png").is_file()
    assert "Friedman" in (d / "relatorio_roc_auc.md").read_text(encoding="utf-8")
    top_features = pd.read_csv(d / "top_5_features_por_modelo.csv")
    top_features_txt = (d / "top_5_features_por_modelo.txt").read_text(encoding="utf-8").splitlines()
    assert len(top_features) == 10
    assert top_features.groupby("modelo").size().eq(5).all()
    assert "bordas e sensores" in top_features["cenario"].tolist()
    assert len(top_features_txt) == 1
    assert top_features_txt[0].startswith("frequencia+geometrica+bordas e sensores - ")
    assert top_features_txt[0].count(";") == 4
    assert "[modelo: conjunto_70_30]" in top_features_txt[0]
    tabela_tex = arquivo_tex.read_text(encoding="utf-8")
    assert "Gerado automaticamente por codes/analisar_cenarios.py" in tabela_tex
    assert r"\begin{table}[htbp]" in tabela_tex
    assert r"\multicolumn{4}{@{}l}{\textbf{\texttt{conjunto\_70\_30}}}" in tabela_tex
    assert r"\caption{Cinco vari\'aveis mais importantes" in tabela_tex
    tabela_saida = pd.read_csv(d / "tabela_roc_auc.csv")
    assert "bordas e sensores" in tabela_saida.columns
    assert "misto" not in tabela_saida.columns
    assert "Cinco features mais importantes por modelo" in (d / "relatorio_roc_auc.md").read_text(encoding="utf-8")

    # modo reduzido (sem predicoes)
    import shutil; shutil.rmtree(saida / "predicoes")
    linhas = [{"dataset_treino": f"d{k}", "dataset_teste": f"d{k}", "cenario": c,
               "roc_auc": .5 + .1 * i + .01 * k, "acuracia": .5 + .1 * i + .01 * k}
              for k in range(3) for i, c in enumerate(("a", "b", "c"))]
    pd.DataFrame(linhas).to_csv(saida / "resumo_cruzado.csv", index=False)
    r2 = ac.analisar(saida, n_boot=10, dir_destino=tmp_path / "d2")
    assert r2["modo"] == "resumo" and (tmp_path / "d2" / "relatorio_roc_auc.md").is_file()
    assert (tmp_path / "d2" / "mapa_acuracia.png").is_file()


def test_diretorio_padrao_cli_e_ancorado_na_raiz_do_projeto():
    esperado = Path(ac.__file__).resolve().parent.parent / "analysis_results" / "cross_dataset"
    assert ac._parser().parse_args([]).dir == esperado


def test_predicoes_desalinhadas_dao_erro(tmp_path):
    p = tmp_path / "predicoes"; p.mkdir()
    for cen, ids in (("a", [0, 1, 2, 3]), ("b", [0, 1, 2, 9])):
        pd.DataFrame({"experimento": "x", "dataset_treino": "t", "dataset_teste": "t", "cenario": cen,
                      "image_id": ids, "grupo": ["g"] * 4, "y_true": [0, 1, 0, 1], "y_proba": [.1, .9, .2, .8],
                      "limiar_cv": .5}).to_csv(p / f"{cen}.csv", index=False)
    with pytest.raises(ValueError, match="desalinhados"):
        ac.carregar_predicoes(p)