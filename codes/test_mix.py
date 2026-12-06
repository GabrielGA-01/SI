import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mix as mx
import pre_processing as pp
import experimento_cruzado as ec


def _salvar(caminho: Path, arr: np.ndarray) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    buf.tofile(str(caminho))


def _foto(prnu: np.ndarray, seed: int, forca: float = 0.02) -> np.ndarray:
    """Foto sintética: cena suave + PRNU do sensor + ruído; contraste suficiente para blocos válidos."""
    h, w = prnu.shape
    r = np.random.default_rng(seed)
    cena = cv2.GaussianBlur(r.normal(128, 60, (h, w)).astype(np.float32), (0, 0), 3)
    return np.clip(cena * (1 + forca * prnu) + r.normal(0, 1.5, (h, w)), 0, 255).astype(np.uint8)


def _criar_dataset(raiz: Path, n_auth=8, n_splc=8, h=128, w=160, seed=0, mesmo_sensor=True) -> Path:
    prnu = np.random.default_rng(seed).normal(0, 1, (h, w)).astype(np.float32)
    outro = np.random.default_rng(seed + 99).normal(0, 1, (h, w)).astype(np.float32)
    for i in range(n_auth):
        _salvar(raiz / "4cam_auth" / f"a{i}.png", _foto(prnu, 10 + i))
    for i in range(n_splc):
        _salvar(raiz / "4cam_splc" / f"s{i}.png", _foto(prnu if mesmo_sensor else outro, 500 + i))
    return raiz


# ------------------------------------------------------- métricas em lote == referência
def test_janelas_em_lote_iguais_as_funcoes_por_bloco():
    rng = np.random.default_rng(0)
    h, w, bs, step = 100, 150, 32, 16
    gray = rng.normal(120, 30, (h, w)).astype(np.float32)
    res = rng.normal(0, 1, (h, w)).astype(np.float32)
    ref = rng.normal(0, 1, (h, w)).astype(np.float64)
    ref = (ref - ref.mean()) / np.linalg.norm(ref - ref.mean())

    var = mx._variancia_janelas(gray, bs, step)
    rms = mx._rms_janelas(res, bs, step)
    cor = mx._correlacao_janelas(res, ref, bs, step)
    rs, cs = mx._posicoes(h, w, bs, step)
    assert var.shape == rms.shape == cor.shape == (len(rs), len(cs))

    for i, r0 in enumerate(rs):
        for j, c0 in enumerate(cs):
            b_g = gray[r0:r0 + bs, c0:c0 + bs]
            b_r = res[r0:r0 + bs, c0:c0 + bs]
            b_f = ref[r0:r0 + bs, c0:c0 + bs]
            assert var[i, j] == pytest.approx(float(np.var(b_g)), rel=1e-4)
            assert rms[i, j] == pytest.approx(float(np.sqrt(np.mean(b_r ** 2))), rel=1e-5)
            assert cor[i, j] == pytest.approx(mx._correlacao_bloco_prnu(b_r, b_f), abs=1e-4)


def test_correlacao_bloco_casos_limite():
    assert np.isnan(mx._correlacao_bloco_prnu(np.ones((4, 4)), None))
    assert np.isnan(mx._correlacao_bloco_prnu(np.ones((4, 4)), np.ones((5, 5))))
    assert mx._correlacao_bloco_prnu(np.ones((4, 4)), np.ones((4, 4))) == 0.0  # sem variação


def test_normalizar_referencia():
    soma = np.random.default_rng(1).normal(0, 1, (10, 12))
    ref = mx._normalizar_referencia(soma, 4)
    assert abs(ref.mean()) < 1e-12 and np.linalg.norm(ref) == pytest.approx(1.0)
    assert mx._normalizar_referencia(np.zeros((5, 5)), 3) is None


# ------------------------------------------------------------------- conversões
def test_8bit_nao_e_esticado_e_16bit_tem_escala_fixa():
    img = np.full((8, 8), 110, np.uint8)
    img[0, 0], img[0, 1] = 100, 120
    out = mx._para_cinza_u8(img)
    assert out.min() == 100 and out.max() == 120
    assert mx._para_u8(np.array([[0, 257 * 100, 65535]], np.uint16)).tolist() == [[0, 100, 255]]


@pytest.mark.parametrize("canais", [1, 2, 3, 4])
def test_cinza_para_qualquer_numero_de_canais(canais):
    img = np.random.default_rng(0).integers(0, 255, (20, 24, canais), dtype=np.uint8)
    assert mx._para_cinza_u8(img).shape == (20, 24)


def test_z_mad_preserva_nan_e_usa_blocos_validos():
    df = pd.DataFrame({"v": [1.0, 2.0, 3.0, np.nan, 100.0], "bloco_valido": [True, True, True, True, False]})
    z = mx._normalizar_z_mad(df.copy(), "v", "z")["z"]
    assert np.isnan(z[3]) and z[1] == pytest.approx(0.0)
    zt = mx._normalizar_z_mad(df.copy(), "v", "z", usar_abs_desvio=True)["z"]
    assert (zt.dropna() >= 0).all()
    todo_nan = pd.DataFrame({"v": [np.nan, np.nan], "bloco_valido": [True, True]})
    assert mx._normalizar_z_mad(todo_nan, "v", "z")["z"].isna().all()


# ------------------------------------------------- vazamento de rótulo (o ponto central)
def test_sem_vazamento_de_rotulo_no_cenario_nulo(tmp_path):
    """Autênticas e 'adulteradas' vêm da mesma distribuição: prnu_corr não pode separar as classes.

    Com a referência do código original (autêntica incluída na própria referência) a diferença
    média entre as classes era ~+0.025 e o AUC 1.0.
    """
    data = _criar_dataset(tmp_path / "data", n_auth=10, n_splc=10)
    _, df, _, _ = mx.rodar_analise_mista(
        data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False
    )
    por_img = df.dropna(subset=["prnu_corr"]).groupby(["image_id", "label"]).prnu_corr.mean().reset_index()
    medias = por_img.groupby("label").prnu_corr.mean()
    assert abs(medias["4cam_auth"] - medias["4cam_splc"]) < 0.005
    assert medias.min() > 0.3  # sanidade: a referência de fato correlaciona com o sensor


def test_referencia_de_autentica_exclui_a_propria_imagem(tmp_path):
    """Com N autênticas, a correlação da autêntica X usa uma referência sem X."""
    data = _criar_dataset(tmp_path / "data", n_auth=4, n_splc=1)
    _, df, _, _ = mx.rodar_analise_mista(
        data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False
    )
    # reconstrói à mão a referência LOO de a0 e compara com a correlação do primeiro bloco
    def residuo(nome, pasta):
        im = cv2.imdecode(np.fromfile(str(data / pasta / nome), np.uint8), cv2.IMREAD_UNCHANGED)
        return mx._extrair_residuo_prnu(mx._para_cinza_u8(im).astype(np.float32))

    res = {f"a{i}.png": residuo(f"a{i}.png", "4cam_auth") for i in range(4)}
    soma = sum(r.astype(np.float64) for r in res.values())
    ref = mx._normalizar_referencia(soma - res["a0.png"], 3)
    esperado = mx._correlacao_bloco_prnu(res["a0.png"][0:64, 0:64], ref[0:64, 0:64])
    obtido = df[(df.image_id == "a0.png") & (df.win_r == 0) & (df.win_c == 0)].prnu_corr.iloc[0]
    assert obtido == pytest.approx(esperado, abs=1e-4)


def test_adulterada_de_outro_sensor_correlaciona_menos(tmp_path):
    """Sinal real preservado: imagens de outro sensor ficam bem abaixo das autênticas."""
    data = _criar_dataset(tmp_path / "data", n_auth=8, n_splc=8, mesmo_sensor=False)
    _, df, _, _ = mx.rodar_analise_mista(
        data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False
    )
    medias = df.dropna(subset=["prnu_corr"]).groupby("label").prnu_corr.mean()
    assert medias["4cam_auth"] - medias["4cam_splc"] > 0.3


def test_sem_referencia_quando_poucas_autenticas(tmp_path, capsys):
    data = _criar_dataset(tmp_path / "data", n_auth=2, n_splc=3)  # n_aut-1 = 1 < 2
    _, df, _, _ = mx.rodar_analise_mista(
        data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False
    )
    assert df["prnu_corr"].isna().all() and df["z_prnu_corr_anomalia"].isna().all()
    assert "sem referência" in capsys.readouterr().out
    _, df2, _, _ = mx.rodar_analise_mista(
        data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f2", salvar_mapas=False,
        min_imagens_referencia=2,
    )
    assert df2["prnu_corr"].isna().all()


def test_aviso_quando_ausencia_de_referencia_difere_entre_classes(tmp_path, capsys):
    data = _criar_dataset(tmp_path / "data", n_auth=5, n_splc=3)
    # adulteradas com outra resolução: nenhuma autêntica tem essa forma
    prnu2 = np.random.default_rng(7).normal(0, 1, (96, 128)).astype(np.float32)
    for i in range(3):
        _salvar(data / "4cam_splc" / f"x{i}.png", _foto(prnu2, 900 + i))
    mx.rodar_analise_mista(data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False)
    assert "tem_ref_prnu" in capsys.readouterr().out


# ------------------------------------------------------------------ ponta a ponta
def test_pipeline_ponta_a_ponta_e_ignoradas(tmp_path):
    data = _criar_dataset(tmp_path / "data", n_auth=5, n_splc=3)
    _salvar(data / "4cam_splc" / "pequena.png", np.zeros((10, 10), np.uint8))
    (data / "4cam_splc" / "corrompida.png").write_bytes(b"lixo")
    _salvar(data / "4cam_auth" / "pequena_auth.png", np.zeros((10, 10), np.uint8))
    feat = tmp_path / "feat"
    df_b, df_p, csv_b, csv_p = mx.rodar_analise_mista(
        data_dir=data, maps_dir=tmp_path / "m", features_dir=feat, salvar_mapas=False
    )
    assert list(df_b.columns) == mx.COLUNAS_BORDAS and list(df_p.columns) == mx.COLUNAS_PRNU
    assert csv_b.is_file() and csv_p.is_file()
    assert df_b["image_id"].nunique() == 8  # 5 + 3 válidas (128x160, bloco 64, passo 32 -> 3x4 = 12 janelas)
    assert len(df_b) == 8 * 12
    ign = pd.read_csv(feat / mx.NOME_CSV_IGNORADAS).set_index("image_id")
    assert set(ign.index) == {"pequena.png", "corrompida.png", "pequena_auth.png"}
    assert ign.loc["corrompida.png", "motivo"] == "falha ao ler"
    assert ign.loc["pequena_auth.png", "motivo"] == "menor que block_size"


def test_ignoradas_antigo_removido_e_caminho_com_acento(tmp_path):
    data = _criar_dataset(tmp_path / "dádos açaí", n_auth=4, n_splc=2)
    feat = tmp_path / "feat"
    feat.mkdir()
    (feat / mx.NOME_CSV_IGNORADAS).write_text("lixo")
    maps = tmp_path / "mápas"
    mx.rodar_analise_mista(data_dir=data, maps_dir=maps, features_dir=feat, salvar_mapas=True)
    assert not (feat / mx.NOME_CSV_IGNORADAS).exists()
    assert (maps / "4cam_auth" / "a0_misto.png").is_file()


def test_validacoes(tmp_path):
    data = tmp_path / "data"
    _salvar(data / "4cam_auth" / "x" / "a.png", np.zeros((70, 70), np.uint8))
    _salvar(data / "4cam_auth" / "y" / "a.png", np.zeros((70, 70), np.uint8))
    with pytest.raises(ValueError, match="repetidos"):
        mx.rodar_analise_mista(data_dir=data, maps_dir=tmp_path / "m", features_dir=tmp_path / "f", salvar_mapas=False)
    with pytest.raises(FileNotFoundError):
        mx.rodar_analise_mista(data_dir=tmp_path / "vazio", maps_dir=tmp_path / "m", features_dir=tmp_path / "f",
                               salvar_mapas=False)
    for kwargs in ({"block_size": 8}, {"step": 0}, {"margem_halo": 0}, {"min_imagens_referencia": 1}):
        with pytest.raises(ValueError):
            mx.rodar_analise_mista(**kwargs)


def test_contrato_com_preprocessamento_e_experimento(tmp_path):
    data = _criar_dataset(tmp_path / "data", n_auth=5, n_splc=3)
    feat = tmp_path / "feat"
    mx.rodar_analise_mista(data_dir=data, maps_dir=tmp_path / "m", features_dir=feat, salvar_mapas=False)
    ds, _ = pp.rodar_pre_processamento(features_dir=feat, output_csv=tmp_path / "o" / "d.csv", exibir_linhas=0)
    assert len(ds) == 8
    # colunas de PRNU/halo que o experimento espera (as de contexto vêm do ruído do frequency.py)
    esperadas = {c for c in ec.FEATURES_MISTO if c.startswith(("borda_", "z_borda", "prnu_", "z_prnu", "tem_ref"))}
    assert esperadas <= set(ds.columns), sorted(esperadas - set(ds.columns))
    assert (ds["tem_ref_prnu"] == 1.0).all()