import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import frequency as fq
import pre_processing as pp
import experimento_cruzado as ec


def _mascara_e_janela(bs: int = 64, raio: int = 12):
    cy = cx = bs // 2
    y, x = np.ogrid[:bs, :bs]
    mascara = ((y - cy) ** 2 + (x - cx) ** 2) >= raio ** 2
    return np.outer(np.hanning(bs), np.hanning(bs)), mascara


def _salvar_img(caminho: Path, h: int, w: int, seed: int, plano: bool = False) -> None:
    rng = np.random.default_rng(seed)
    if plano:
        arr = np.full((h, w), 128, dtype=np.uint8)
    else:
        base = np.linspace(40, 200, w)[None, :].repeat(h, axis=0)
        arr = np.clip(base + rng.normal(0, 12, (h, w)), 0, 255).astype(np.uint8)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(str(caminho))


# ---------------------------------------------------------------- equivalência
@pytest.mark.parametrize("tamanho", [64, 17])
def test_haar_em_lote_igual_a_referencia(tamanho):
    blocos = np.random.default_rng(0).normal(100, 20, (12, tamanho, tamanho)).astype(np.float32)
    ref = [fq._ruido_mad_haar_hh(b) for b in blocos]
    np.testing.assert_allclose(fq._ruido_mad_haar_hh_lote(blocos), ref, rtol=1e-6)


def test_reamostragem_em_lote_igual_a_referencia():
    janela, mascara = _mascara_e_janela()
    blocos = np.random.default_rng(1).normal(100, 20, (10, 64, 64)).astype(np.float32)
    ref = [fq._calcular_score_reamostragem(b, janela, mascara) for b in blocos]
    np.testing.assert_allclose(fq._score_reamostragem_lote(blocos, janela, mascara), ref, rtol=1e-5)


def test_reamostragem_em_lotes_menores_que_o_total(monkeypatch):
    janela, mascara = _mascara_e_janela()
    blocos = np.random.default_rng(2).normal(100, 20, (7, 64, 64)).astype(np.float32)
    inteiro = fq._score_reamostragem_lote(blocos, janela, mascara)
    monkeypatch.setattr(fq, "LOTE_JANELAS", 3)
    np.testing.assert_allclose(fq._score_reamostragem_lote(blocos, janela, mascara), inteiro)


def test_z_robusto_e_wrapper_dataframe():
    valores = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    validos = np.array([True, True, True, True, False])
    z = fq._z_robusto(valores, validos)
    # estatísticas só dos válidos: mediana 2.5, MAD 1.0
    assert z[0] == pytest.approx((1.0 - 2.5) / (1.4826 * 1.0 + 1e-6))
    df = pd.DataFrame({"v": valores, "bloco_valido": validos})
    np.testing.assert_allclose(fq._normalizar_z_mad(df, "v", "z")["z"].to_numpy(), z)


def test_z_robusto_sem_blocos_validos_usa_todos():
    z = fq._z_robusto(np.array([1.0, 2.0, 3.0]), np.array([False, False, False]))
    assert np.isfinite(z).all() and z[1] == pytest.approx(0.0)


def test_imagem_plana_nao_gera_nan():
    janela, mascara = _mascara_e_janela()
    gray = np.full((96, 96), 128, dtype=np.float32)
    a = fq._analisar_imagem(gray, 64, 32, janela, mascara, var_minima=25.0)
    assert not a["bloco_valido"].any()
    assert np.isfinite(fq._z_robusto(a["ruido_mad"], a["bloco_valido"])).all()
    assert np.isfinite(fq._z_robusto(a["pico_reamostragem"], a["bloco_valido"])).all()


# ---------------------------------------------------------------- ponta a ponta
@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "data"
    _salvar_img(data / "4cam_auth" / "a1.png", 128, 160, 1)
    _salvar_img(data / "4cam_auth" / "a2.png", 128, 160, 2)
    _salvar_img(data / "4cam_splc" / "s1.png", 128, 160, 3)
    _salvar_img(data / "4cam_splc" / "s2.png", 128, 160, 4)
    _salvar_img(data / "4cam_splc" / "pequena.png", 20, 20, 5)
    (data / "4cam_splc" / "corrompida.png").write_bytes(b"isto nao e uma imagem")
    return data


def test_pipeline_ponta_a_ponta_iguala_referencia(dataset, tmp_path):
    feat = tmp_path / "feat"
    df_r, df_a, csv_r, csv_a = fq.rodar_analise_frequencia(
        data_dir=dataset, maps_dir=tmp_path / "maps", features_dir=feat, salvar_mapas=False
    )

    # 128x160, bloco 64, passo 32 -> 3 linhas x 4 colunas = 12 janelas por imagem válida
    assert len(df_r) == len(df_a) == 4 * 12
    assert list(df_r.columns) == fq.COLUNAS_RUIDO and list(df_a.columns) == fq.COLUNAS_REAMOSTRAGEM
    assert csv_r.is_file() and csv_a.is_file()

    # imagens ignoradas ficam registradas com o motivo
    ign = pd.read_csv(feat / fq.NOME_CSV_IGNORADAS).set_index("image_id")
    assert set(ign.index) == {"pequena.png", "corrompida.png"}
    assert ign.loc["corrompida.png", "motivo"] == "falha_leitura"
    assert ign.loc["pequena.png", "motivo"].startswith("menor_que_block_size")

    # confere cada janela da primeira imagem com as funções de referência por bloco
    gray = cv2.imread(str(dataset / "4cam_auth" / "a1.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    janela, mascara = _mascara_e_janela()
    sub = df_r[df_r["image_id"] == "a1.png"].reset_index(drop=True)
    sub_a = df_a[df_a["image_id"] == "a1.png"].reset_index(drop=True)
    for i, linha in sub.iterrows():
        y0, x0 = int(linha["y0"]), int(linha["x0"])
        bloco = gray[y0:y0 + 64, x0:x0 + 64]
        assert linha["ruido_mad"] == pytest.approx(fq._ruido_mad_haar_hh(bloco), rel=1e-5)
        assert linha["textura_var"] == pytest.approx(float(np.var(bloco)), rel=1e-4)
        assert sub_a.loc[i, "pico_reamostragem"] == pytest.approx(
            fq._calcular_score_reamostragem(bloco, janela, mascara), rel=1e-4
        )
    assert sub["win_r"].tolist() == [0] * 4 + [1] * 4 + [2] * 4
    assert sub["win_c"].tolist() == [0, 1, 2, 3] * 3


def test_sem_ignoradas_remove_arquivo_antigo(tmp_path):
    data = tmp_path / "data"
    _salvar_img(data / "4cam_auth" / "a.png", 96, 96, 1)
    feat = tmp_path / "feat"
    feat.mkdir()
    (feat / fq.NOME_CSV_IGNORADAS).write_text("lixo")
    fq.rodar_analise_frequencia(data_dir=data, maps_dir=tmp_path / "m", features_dir=feat, salvar_mapas=False)
    assert not (feat / fq.NOME_CSV_IGNORADAS).exists()


def test_caminho_com_acentos_e_mapas(tmp_path):
    data = tmp_path / "dádos açaí"
    _salvar_img(data / "4cam_auth" / "a.png", 96, 96, 1)
    maps = tmp_path / "mápas"
    df_r, _, _, _ = fq.rodar_analise_frequencia(
        data_dir=data, maps_dir=maps, features_dir=tmp_path / "f", salvar_mapas=True
    )
    assert len(df_r) > 0
    assert (maps / "4cam_auth" / "a_freq.png").is_file()


def test_nomes_repetidos_em_subpastas_falham(tmp_path):
    data = tmp_path / "data"
    _salvar_img(data / "4cam_auth" / "x" / "a.png", 96, 96, 1)
    _salvar_img(data / "4cam_auth" / "y" / "a.png", 96, 96, 2)
    with pytest.raises(ValueError, match="repetidos"):
        fq.rodar_analise_frequencia(
            data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False
        )


def test_sem_imagens_falha(tmp_path):
    with pytest.raises(FileNotFoundError):
        fq.rodar_analise_frequencia(
            data_dir=tmp_path / "vazio", maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False
        )


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        fq.rodar_analise_frequencia(block_size=8)
    with pytest.raises(ValueError):
        fq.rodar_analise_frequencia(step=0)
    with pytest.raises(ValueError):
        fq.rodar_analise_frequencia(raio_corte=100)


def test_contrato_com_preprocessamento_e_experimento(dataset, tmp_path):
    feat = tmp_path / "feat"
    fq.rodar_analise_frequencia(data_dir=dataset, maps_dir=tmp_path / "m", features_dir=feat, salvar_mapas=False)
    ds, _ = pp.rodar_pre_processamento(
        features_dir=feat, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0
    )
    assert len(ds) == 4
    assert set(ec.FEATURES_FREQUENCIA) <= set(ds.columns), sorted(set(ec.FEATURES_FREQUENCIA) - set(ds.columns))
    # z-scores por imagem: mediana dos válidos ~ 0 por construção
    assert ds["z_ruido_mediana"].abs().max() < 1.0