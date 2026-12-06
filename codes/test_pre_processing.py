import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pre_processing as pp
import experimento_cruzado as ec


def test_pre_processamento_columbia_gera_tres_analises(monkeypatch, tmp_path):
    import frequency
    import geometry
    import mix

    chamadas = []
    for nome, modulo, funcao in (
        ("frequencia", frequency, "rodar_analise_frequencia"),
        ("geometria", geometry, "rodar_analise_geometria"),
        ("mista", mix, "rodar_analise_mista"),
    ):
        monkeypatch.setattr(
            modulo,
            funcao,
            lambda _nome=nome, **kwargs: chamadas.append((_nome, kwargs)),
        )

    dataset_esperado = pd.DataFrame({"label": ["4cam_auth"]})
    monkeypatch.setattr(
        pp,
        "rodar_pre_processamento",
        lambda **kwargs: (dataset_esperado, kwargs["output_csv"]),
    )
    data_dir = tmp_path / "data" / "columbia"
    features_dir = tmp_path / "features" / "columbia"

    dataset = pp.rodar_pre_processamento_columbia(data_dir, features_dir)

    assert dataset is dataset_esperado
    assert [nome for nome, _ in chamadas] == ["frequencia", "geometria", "mista"]
    for _, kwargs in chamadas:
        assert kwargs["data_dir"] == data_dir
        assert kwargs["features_dir"] == features_dir
        assert kwargs["salvar_mapas"] is False
    assert chamadas[0][1]["maps_dir"].name == "frequency"
    assert chamadas[1][1]["maps_dir"].name == "geometry"
    assert chamadas[2][1]["maps_dir"].name == "mixed"


def _janelas(valores, label="4cam_auth", image_id="a.tif", validos=None, col="z_ruido"):
    df = pd.DataFrame({"image_id": image_id, "label": label, col: valores})
    if validos is not None:
        df["bloco_valido"] = validos
    return df


def test_agregar_metrica_valores_basicos():
    df = _janelas([1.0, 2.0, 3.0, 4.0])
    out = pp._agregar_metrica_janela(df, "z_ruido", "z_ruido").iloc[0]
    assert out["z_ruido_mediana"] == 2.5
    assert out["z_ruido_p90"] == pytest.approx(np.percentile([1, 2, 3, 4], 90))
    assert out["z_ruido_max"] == 4.0
    assert out["z_ruido_std"] == pytest.approx(np.std([1, 2, 3, 4]))
    assert out["z_ruido_frac_alto"] == 0.5  # 3 e 4 > 2.5


def test_agregar_metrica_filtra_blocos_invalidos_bool_e_texto():
    for validos in ([True, True, False], ["True", "True", "False"], [1, 1, 0]):
        df = _janelas([1.0, 2.0, 100.0], validos=validos)
        out = pp._agregar_metrica_janela(df, "z_ruido", "z_ruido").iloc[0]
        assert out["z_ruido_max"] == 2.0, validos


def test_agregar_metrica_ignora_nan_e_inf():
    df = _janelas([1.0, np.nan, np.inf, 3.0])
    out = pp._agregar_metrica_janela(df, "z_ruido", "z_ruido").iloc[0]
    assert out["z_ruido_max"] == 3.0
    assert out["z_ruido_frac_alto"] == 0.5


def test_agregar_metrica_coluna_ausente_ou_vazio():
    assert pp._agregar_metrica_janela(pd.DataFrame(), "x", "p").empty
    assert pp._agregar_metrica_janela(_janelas([1.0]), "inexistente", "p").empty


def test_frac_alto_relativo_independe_da_escala():
    valores = np.array([1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 5.0])
    d1 = _janelas(valores, col="v")
    d10 = _janelas(valores * 10, col="v")
    rel1 = pp._agregar_metrica_janela(d1, "v", "m", relativo=True).iloc[0]["m_frac_alto"]
    rel10 = pp._agregar_metrica_janela(d10, "v", "m", relativo=True).iloc[0]["m_frac_alto"]
    abs1 = pp._agregar_metrica_janela(d1, "v", "m").iloc[0]["m_frac_alto"]
    abs10 = pp._agregar_metrica_janela(d10, "v", "m").iloc[0]["m_frac_alto"]
    assert rel1 == rel10 == pytest.approx(1 / 7)
    assert abs1 != abs10  # o limiar fixo depende da escala


def test_contexto_sem_textura_nem_bloco_valido():
    df = _janelas([1.0, 2.0, 3.0])
    out = pp._agregar_contexto_janelas(df).iloc[0]
    assert out["n_janelas"] == 3
    assert out["frac_bloco_valido"] == 1.0
    assert np.isnan(out["textura_var_mediana"])


def test_contexto_com_bloco_valido_texto():
    df = _janelas([1.0, 2.0, 3.0, 4.0], validos=["True", "False", "True", "nan"])
    df["textura_var"] = [10.0, 20.0, 30.0, 40.0]
    out = pp._agregar_contexto_janelas(df).iloc[0]
    assert out["frac_bloco_valido"] == 0.5
    assert out["textura_var_mediana"] == 25.0


def test_desvio_angular():
    assert pp._desvio_angular_180(pd.Series([30.0, 30.0, 30.0])) == pytest.approx(0.0, abs=1e-6)
    assert pp._desvio_angular_180(pd.Series([10.0])) == 0.0
    # 10° e 170° são quase paralelos (axial); 0° e 90° são perpendiculares
    assert pp._desvio_angular_180(pd.Series([10.0, 170.0])) < pp._desvio_angular_180(pd.Series([0.0, 90.0]))


def test_agregar_segmentos():
    df = pd.DataFrame({
        "image_id": ["a", "a", "a", "b"],
        "label": ["4cam_auth"] * 4,
        "comprimento": [10.0, 20.0, 30.0, np.nan],
        "angulo_graus": [0.0, 0.0, 0.0, 45.0],
    })
    out = pp._agregar_segmentos(df).set_index("image_id")
    assert out.loc["a", "n_segmentos"] == 3
    assert out.loc["a", "comp_soma"] == 60.0
    assert out.loc["a", "comp_media"] == 20.0
    assert out.loc["a", "comp_p90"] == pytest.approx(28.0)
    assert out.loc["a", "ang_std"] == pytest.approx(0.0, abs=1e-6)
    assert out.loc["b", "comp_soma"] == 0.0 and out.loc["b", "comp_media"] == 0.0


def test_pontos_fuga_colunas_ausentes_e_razao_segura():
    df = pd.DataFrame({
        "image_id": ["a", "b", "b"],
        "label": ["4cam_auth"] * 3,
        "n_linhas": [5, 4, 4],
        "vp1_votos_comp": [0.0, 10.0, 10.0],
        "vp2_votos_comp": [3.0, 5.0, 5.0],
    })  # sem vp1_x/vp1_y/vp2_x/vp2_y
    out = pp._preparar_pontos_fuga(df).set_index("image_id")
    assert len(out) == 2  # duplicata removida
    assert out.loc["a", "razao_votos_vp2_vp1"] == 0.0  # vp1 sem votos: sem explosão
    assert out.loc["b", "razao_votos_vp2_vp1"] == pytest.approx(0.5)
    assert out["vp1_presente"].sum() == 0


def _escrever_csvs_sinteticos(pasta: Path, rng: np.random.Generator) -> None:
    imagens = [("a1.tif", "4cam_auth"), ("a2.tif", "4cam_auth"), ("s1.tif", "4cam_splc"), ("s2.tif", "4cam_splc")]

    def por_janela(extra: dict) -> pd.DataFrame:
        linhas = []
        for img, lab in imagens:
            for w in range(6):
                linha = {"image_id": img, "label": lab, "win_r": w, "bloco_valido": w != 5}
                linha.update({k: float(rng.normal(v, 1.0)) for k, v in extra.items()})
                linhas.append(linha)
        return pd.DataFrame(linhas)

    por_janela({"ruido_mad": 2.0, "z_ruido": 0.0, "textura_var": 5.0}).to_csv(pasta / "ruido_haar_hh.csv", index=False)
    por_janela({"pico_reamostragem": 2.0, "z_reamostragem": 0.0}).to_csv(pasta / "reamostragem_fft.csv", index=False)
    por_janela({"borda_halo": 2.0, "z_borda": 0.0}).to_csv(pasta / "bordas_halo.csv", index=False)
    por_janela({
        "prnu_rms": 2.0, "z_prnu_rms": 0.0, "z_prnu_corr_anomalia": 0.0, "prnu_corr": 0.1,
    }).to_csv(pasta / "ruido_prnu.csv", index=False)

    pd.DataFrame([
        {"image_id": img, "label": lab, "n_linhas": 8, "vp1_x": 1.0, "vp1_y": 2.0, "vp1_votos_comp": 30.0,
         "vp2_x": 3.0, "vp2_y": 4.0, "vp2_votos_comp": 12.0}
        for img, lab in imagens
    ]).to_csv(pasta / "pontos_fuga.csv", index=False)

    pd.DataFrame([
        {"image_id": img, "label": lab, "comprimento": float(rng.uniform(10, 50)), "angulo_graus": float(rng.uniform(0, 180))}
        for img, lab in imagens for _ in range(7)
    ]).to_csv(pasta / "segmentos_linhas.csv", index=False)


def test_pipeline_completo_cobre_todas_as_features_do_experimento(tmp_path):
    _escrever_csvs_sinteticos(tmp_path, np.random.default_rng(0))
    saida = tmp_path / "out" / "dataset_features.csv"

    dataset, caminho = pp.rodar_pre_processamento(
        features_dir=tmp_path, output_csv=saida, salvar_dataset=True, exibir_linhas=0
    )

    assert caminho == saida and saida.is_file()
    assert len(dataset) == 4
    assert dataset["image_id"].is_unique
    assert dict(zip(dataset["label"], dataset["alvo_splicing"])) == {"4cam_auth": 0, "4cam_splc": 1}

    esperadas = set(ec.CENARIOS_FEATURES["frequencia+geometrica+misto"])
    assert esperadas <= set(dataset.columns), sorted(esperadas - set(dataset.columns))

    # contrato: n_janelas conta as 6 janelas; fração válida exclui a janela 5
    assert (dataset["n_janelas"] == 6).all()
    assert dataset["frac_bloco_valido"].eq(5 / 6).all()
    # arquivos de análise copiados para a pasta de saída
    assert (saida.parent / "segmentos_linhas.csv").is_file()


def test_pipeline_frac_alto_relativo_roda(tmp_path):
    _escrever_csvs_sinteticos(tmp_path, np.random.default_rng(1))
    dataset, _ = pp.rodar_pre_processamento(
        features_dir=tmp_path, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0,
        frac_alto_relativo_bruto=True,
    )
    assert dataset["ruido_mad_frac_alto"].between(0, 1).all()


def test_pipeline_estrito_falha_com_arquivo_ausente(tmp_path):
    _escrever_csvs_sinteticos(tmp_path, np.random.default_rng(2))
    (tmp_path / "pontos_fuga.csv").unlink()
    with pytest.raises(FileNotFoundError):
        pp.rodar_pre_processamento(
            features_dir=tmp_path, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0, estrito=True
        )
    # sem modo estrito apenas avisa e segue, com colunas de VP zeradas
    dataset, _ = pp.rodar_pre_processamento(
        features_dir=tmp_path, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0
    )
    assert (dataset["vp1_presente"] == 0).all()


def test_pipeline_rotulo_desconhecido_falha(tmp_path):
    _escrever_csvs_sinteticos(tmp_path, np.random.default_rng(3))
    for nome in pp.ARQUIVOS_ANALISES:
        caminho = tmp_path / nome
        df = pd.read_csv(caminho)
        df["label"] = df["label"].replace({"4cam_splc": "outro"})
        df.to_csv(caminho, index=False)
    with pytest.raises(ValueError, match="Rótulos desconhecidos"):
        pp.rodar_pre_processamento(
            features_dir=tmp_path, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0
        )


def test_pipeline_sem_dados_falha(tmp_path):
    with pytest.raises(ValueError):
        pp.rodar_pre_processamento(
            features_dir=tmp_path, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0
        )