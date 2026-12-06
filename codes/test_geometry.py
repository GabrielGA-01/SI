import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geometry as gm
import pre_processing as pp
import experimento_cruzado as ec


def _salvar(caminho: Path, arr: np.ndarray) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(str(caminho))


def _img_com_linhas(h: int = 400, w: int = 600) -> np.ndarray:
    img = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (w - 50, h - 50), 255, 3)
    cv2.line(img, (50, 50), (w - 50, h - 50), 255, 3)
    cv2.line(img, (50, h - 50), (w - 50, 50), 255, 3)
    cv2.line(img, (w // 2, 50), (w // 2, h - 50), 255, 3)
    return img


def _segmento(x1, y1, x2, y2):
    return {
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "comprimento": float(np.hypot(x2 - x1, y2 - y1)),
        "angulo_graus": float(np.degrees(np.arctan2(y2 - y1, x2 - x1))),
    }


def _feixe(ponto, angulos_graus, d_ini, d_fim):
    px, py = ponto
    segs = []
    for a in angulos_graus:
        ux, uy = np.cos(np.radians(a)), np.sin(np.radians(a))
        segs.append(_segmento(px + d_fim * ux, py + d_fim * uy, px + d_ini * ux, py + d_ini * uy))
    return segs


# ------------------------------------------------------------ geometria projetiva
def test_reta_passa_pelos_pontos_e_e_normalizada():
    l = gm._reta_homogenea(0, 0, 10, 10)
    assert np.hypot(l[0], l[1]) == pytest.approx(1.0)
    for x, y in ((0, 0), (10, 10), (5, 5)):
        assert abs(l[0] * x + l[1] * y + l[2]) < 1e-9
    assert not gm._reta_homogenea(3, 3, 3, 3).any()


def test_intersecao():
    x = gm._intersecao_retas(gm._reta_homogenea(0, 0, 10, 10), gm._reta_homogenea(0, 10, 10, 0))
    assert x == pytest.approx((5.0, 5.0))
    assert gm._intersecao_retas(gm._reta_homogenea(0, 0, 10, 0), gm._reta_homogenea(0, 5, 10, 5)) is None


def test_pontos_de_fuga_com_solucao_conhecida():
    p, q = (500.0, 200.0), (100.0, 500.0)
    segs = _feixe(p, [10, 30, 50, 70, 90, 110], 100, 300) + _feixe(q, [0, 20, 40, 60], 50, 200)
    vp = gm.estimar_pontos_de_fuga(segs, largura_img=800, altura_img=600)
    assert (vp["vp1_x"], vp["vp1_y"]) == pytest.approx(p, abs=0.05)
    assert vp["vp1_votos_comp"] == pytest.approx(6 * 200, abs=0.1)
    assert (vp["vp2_x"], vp["vp2_y"]) == pytest.approx(q, abs=0.05)
    assert vp["vp2_votos_comp"] == pytest.approx(4 * 150, abs=0.1)
    assert vp["n_linhas"] == 10
    assert vp["comp_total_considerado"] == pytest.approx(6 * 200 + 4 * 150, abs=0.1)


def test_pontos_de_fuga_poucos_segmentos():
    vp = gm.estimar_pontos_de_fuga([_segmento(0, 0, 100, 0)], 800, 600)
    assert np.isnan(vp["vp1_x"]) and vp["vp1_votos_comp"] == 0.0 and vp["n_linhas"] == 1
    assert vp["comp_total_considerado"] == pytest.approx(100.0)
    vp0 = gm.estimar_pontos_de_fuga([], 800, 600)
    assert vp0["n_linhas"] == 0 and vp0["comp_total_considerado"] == 0.0


def test_pontos_de_fuga_linhas_paralelas_nao_geram_vp():
    segs = [_segmento(0, y, 300, y) for y in (10, 50, 90)]
    vp = gm.estimar_pontos_de_fuga(segs, 800, 600)
    assert np.isnan(vp["vp1_x"])


def test_max_segmentos_limita_votacao():
    segs = _feixe((500.0, 200.0), [10, 30, 50, 70, 90, 110], 100, 300)
    vp = gm.estimar_pontos_de_fuga(segs, 800, 600, max_segmentos=3)
    assert vp["comp_total_considerado"] == pytest.approx(3 * 200, abs=0.1)


# ------------------------------------------------------------------ conversões
def test_8bit_nao_tem_contraste_esticado():
    img = np.full((20, 20), 110, dtype=np.uint8)
    img[0, 0] = 100
    img[0, 1] = 120  # faixa 100..120: o original esticaria para 0..255
    out = gm._para_bgr_u8(img)
    assert out.shape == (20, 20, 3) and out.dtype == np.uint8
    assert out[..., 0].min() == 100 and out[..., 0].max() == 120


def test_16bit_escala_fixa():
    img = np.array([[0, 257 * 100, 65535]], dtype=np.uint16)
    out = gm._para_u8(img)
    assert out.tolist() == [[0, 100, 255]]


@pytest.mark.parametrize("canais", [1, 2, 3, 4])
def test_conversao_para_qualquer_numero_de_canais(canais):
    img = np.random.default_rng(0).integers(0, 255, (20, 24, canais), dtype=np.uint8)
    out = gm._para_bgr_u8(img)
    assert out.shape == (20, 24, 3)


def test_redimensionar_lado_maior():
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    assert gm._redimensionar_lado_maior(img, None) is img
    assert gm._redimensionar_lado_maior(img, 300).shape[:2] == (200, 300)
    assert gm._redimensionar_lado_maior(img, 1200).shape[:2] == (800, 1200)
    assert gm._redimensionar_lado_maior(img, 600) is img


# ----------------------------------------------------------------- por imagem
def test_analisa_imagem_com_linhas(tmp_path):
    _salvar(tmp_path / "a.png", _img_com_linhas())
    segs, vp, motivo = gm.analisar_geometria_imagem(tmp_path / "a.png", "4cam_auth")
    assert motivo is None and len(segs) > 0
    assert vp["n_linhas"] == len(segs)
    assert (vp["largura_img"], vp["altura_img"]) == (600, 400)
    assert vp["image_id"] == "a.png" and vp["label"] == "4cam_auth"
    assert set(vp) >= set(gm.COLUNAS_PONTOS_FUGA)


def test_lado_maior_alvo_muda_dimensoes_reportadas(tmp_path):
    _salvar(tmp_path / "a.png", _img_com_linhas())
    _, vp, _ = gm.analisar_geometria_imagem(tmp_path / "a.png", "x", lado_maior_alvo=300)
    assert (vp["largura_img"], vp["altura_img"]) == (300, 200)


def test_falhas_de_leitura_e_imagem_pequena(tmp_path):
    (tmp_path / "ruim.png").write_bytes(b"nao e imagem")
    assert gm.analisar_geometria_imagem(tmp_path / "ruim.png", "x")[2] == "falha ao ler"
    assert gm.analisar_geometria_imagem(tmp_path / "inexistente.png", "x")[2] == "falha ao ler"
    _salvar(tmp_path / "p.png", np.zeros((10, 10), dtype=np.uint8))
    assert gm.analisar_geometria_imagem(tmp_path / "p.png", "x")[2] == "imagem muito pequena"


def test_imagem_sem_linhas_retorna_vp_vazio(tmp_path):
    _salvar(tmp_path / "plana.png", np.full((200, 200), 90, dtype=np.uint8))
    segs, vp, motivo = gm.analisar_geometria_imagem(tmp_path / "plana.png", "x")
    assert motivo is None and segs == []
    assert vp["n_linhas"] == 0 and np.isnan(vp["vp1_x"])


# ------------------------------------------------------------------ ponta a ponta
@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "data"
    for i in range(2):
        _salvar(data / "4cam_auth" / f"a{i}.png", _img_com_linhas(400, 600 + 10 * i))
        _salvar(data / "4cam_splc" / f"s{i}.png", _img_com_linhas(420, 600 + 10 * i))
    _salvar(data / "4cam_splc" / "pequena.png", np.zeros((8, 8), dtype=np.uint8))
    (data / "4cam_splc" / "corrompida.png").write_bytes(b"lixo")
    return data


def test_pipeline_ponta_a_ponta(dataset, tmp_path):
    feat = tmp_path / "feat"
    df_s, df_v, csv_s, csv_v = gm.rodar_analise_geometria(
        data_dir=dataset, maps_dir=tmp_path / "maps", features_dir=feat, salvar_mapas=False
    )
    assert list(df_s.columns) == gm.COLUNAS_SEGMENTOS
    assert list(df_v.columns) == gm.COLUNAS_PONTOS_FUGA
    assert len(df_v) == 4 and df_v["image_id"].is_unique
    assert csv_s.is_file() and csv_v.is_file()

    ign = pd.read_csv(feat / gm.NOME_CSV_IGNORADAS).set_index("image_id")
    assert set(ign.index) == {"pequena.png", "corrompida.png"}
    assert ign.loc["pequena.png", "motivo"] == "imagem muito pequena"


def test_ignoradas_antigo_e_removido(tmp_path):
    data = tmp_path / "data"
    _salvar(data / "4cam_auth" / "a.png", _img_com_linhas())
    feat = tmp_path / "feat"
    feat.mkdir()
    (feat / gm.NOME_CSV_IGNORADAS).write_text("lixo")
    gm.rodar_analise_geometria(data_dir=data, maps_dir=tmp_path / "m", features_dir=feat, salvar_mapas=False)
    assert not (feat / gm.NOME_CSV_IGNORADAS).exists()


def test_caminhos_com_acento_e_overlay(tmp_path):
    data = tmp_path / "dádos açaí"
    _salvar(data / "4cam_auth" / "a.png", _img_com_linhas())
    maps = tmp_path / "mápas"
    gm.rodar_analise_geometria(data_dir=data, maps_dir=maps, features_dir=tmp_path / "f", salvar_mapas=True)
    assert (maps / "4cam_auth" / "a_geom.png").is_file()


def test_nomes_repetidos_e_sem_imagens(tmp_path):
    data = tmp_path / "data"
    _salvar(data / "4cam_auth" / "x" / "a.png", _img_com_linhas())
    _salvar(data / "4cam_auth" / "y" / "a.png", _img_com_linhas())
    with pytest.raises(ValueError, match="repetidos"):
        gm.rodar_analise_geometria(data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f",
                                   salvar_mapas=False)
    with pytest.raises(FileNotFoundError):
        gm.rodar_analise_geometria(data_dir=tmp_path / "vazio", maps_dir=tmp_path / "m",
                                   features_dir=tmp_path / "f", salvar_mapas=False)


def test_lado_maior_invalido():
    with pytest.raises(ValueError):
        gm.rodar_analise_geometria(lado_maior_alvo=4)


def test_contrato_com_preprocessamento_e_experimento(dataset, tmp_path):
    feat = tmp_path / "feat"
    gm.rodar_analise_geometria(data_dir=dataset, maps_dir=tmp_path / "m", features_dir=feat, salvar_mapas=False)
    ds, _ = pp.rodar_pre_processamento(features_dir=feat, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0)
    assert len(ds) == 4
    assert set(ec.FEATURES_GEOMETRICA) <= set(ds.columns), sorted(set(ec.FEATURES_GEOMETRICA) - set(ds.columns))
    assert (ds["n_segmentos"] > 0).all()