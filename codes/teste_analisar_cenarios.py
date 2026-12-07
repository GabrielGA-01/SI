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


def test_ponta_a_ponta_com_predicoes_e_modo_resumo(tmp_path):
    saida = tmp_path / "saida"; (saida / "predicoes").mkdir(parents=True)
    for k, seed in enumerate((0, 1, 2)):
        y, g, P = _dados(seed=seed)
        for cen in P.columns:
            pd.DataFrame({"experimento": "holdout", "dataset_treino": f"d{k}", "dataset_teste": f"d{k}",
                          "cenario": cen, "image_id": np.arange(len(y)), "grupo": g, "y_true": y,
                          "y_proba": P[cen].to_numpy(), "limiar_cv": .5}
                         ).to_csv(saida / "predicoes" / f"h__d{k}__{cen}.csv", index=False)
    r = ac.analisar(saida, n_boot=50)
    assert r["modo"] == "predicoes" and r["tabela"].shape == (3, 4)
    d = saida / "comparacao_cenarios"
    assert (d / "relatorio_roc_auc.md").is_file()
    assert (d / "tabela_roc_auc.csv").is_file()
    assert "Friedman" in (d / "relatorio_roc_auc.md").read_text(encoding="utf-8")

    # modo reduzido (sem predicoes)
    import shutil; shutil.rmtree(saida / "predicoes")
    linhas = [{"dataset_treino": f"d{k}", "dataset_teste": f"d{k}", "cenario": c, "roc_auc": .5 + .1 * i + .01 * k}
              for k in range(3) for i, c in enumerate(("a", "b", "c"))]
    pd.DataFrame(linhas).to_csv(saida / "resumo_cruzado.csv", index=False)
    r2 = ac.analisar(saida, n_boot=10, dir_destino=tmp_path / "d2")
    assert r2["modo"] == "resumo" and (tmp_path / "d2" / "relatorio_roc_auc.md").is_file()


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