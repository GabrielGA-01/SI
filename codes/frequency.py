"""Análise de frequência: ruído (MAD da sub-banda HH de Haar) e indício de reamostragem (FFT).

Para cada imagem, janelas deslizantes geram duas tabelas por janela (ruído e reamostragem).
Os z-scores são robustos (mediana/MAD) e calculados DENTRO de cada imagem, ou seja, não usam
estatísticas de outras imagens nem de outros datasets.
"""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


EXTENSOES_IMAGEM = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

COLUNAS_RUIDO = [
    "image_id",
    "label",
    "win_r",
    "win_c",
    "y0",
    "x0",
    "textura_var",
    "bloco_valido",
    "ruido_mad",
    "z_ruido",
]

COLUNAS_REAMOSTRAGEM = [
    "image_id",
    "label",
    "win_r",
    "win_c",
    "y0",
    "x0",
    "textura_var",
    "bloco_valido",
    "pico_reamostragem",
    "z_reamostragem",
]

NOME_CSV_IGNORADAS = "imagens_ignoradas_frequencia.csv"

EPS = 1e-6
MAD_PARA_SIGMA = 1.4826
# Janelas por lote nas FFTs (limita memória em imagens grandes).
LOTE_JANELAS = 256


# ----------------------------------------------------------------------------
# Métricas por bloco (implementações de referência, usadas também nos testes)
# ----------------------------------------------------------------------------
def _ruido_mad_haar_hh(bloco: np.ndarray) -> float:
    """Estima o ruído via MAD no sub-banda diagonal HH da wavelet de Haar (1 nível)."""
    h, w = bloco.shape
    h_par = h - (h % 2)
    w_par = w - (w % 2)
    if h_par < 2 or w_par < 2:
        return 0.0

    b = bloco[:h_par, :w_par]
    h_detalhe = (b[:, 0::2] - b[:, 1::2]) / np.sqrt(2.0)
    hh = (h_detalhe[0::2, :] - h_detalhe[1::2, :]) / np.sqrt(2.0)

    med_hh = float(np.median(hh))
    mad_hh = float(np.median(np.abs(hh - med_hh)))
    return 1.4826 * mad_hh


def _calcular_score_reamostragem(
    bloco: np.ndarray,
    janela: np.ndarray,
    mascara_hp: np.ndarray,
) -> float:
    """Estima periodicidade de interpolação via FFT das derivadas de segunda ordem."""
    d2x = cv2.Sobel(bloco, cv2.CV_32F, 2, 0, ksize=3)
    d2y = cv2.Sobel(bloco, cv2.CV_32F, 0, 2, ksize=3)
    d2 = np.hypot(d2x, d2y)

    fft_d2 = np.fft.fftshift(np.fft.fft2(d2 * janela))
    mag_d2 = np.log1p(np.abs(fft_d2))

    valores_hp = mag_d2[mascara_hp]
    if valores_hp.size == 0:
        return 0.0

    pico = float(np.max(valores_hp))
    base = float(np.median(valores_hp))
    return pico / (base + EPS)


# ----------------------------------------------------------------------------
# Versões em lote (mesmos resultados, sem laço Python por FFT/mediana)
# ----------------------------------------------------------------------------
def _ruido_mad_haar_hh_lote(blocos: np.ndarray) -> np.ndarray:
    """Versão vetorizada de `_ruido_mad_haar_hh` para um lote (N, h, w)."""
    n, h, w = blocos.shape
    h_par = h - (h % 2)
    w_par = w - (w % 2)
    if h_par < 2 or w_par < 2:
        return np.zeros(n, dtype=np.float64)

    b = blocos[:, :h_par, :w_par]
    h_detalhe = (b[:, :, 0::2] - b[:, :, 1::2]) / np.sqrt(2.0)
    hh = (h_detalhe[:, 0::2, :] - h_detalhe[:, 1::2, :]) / np.sqrt(2.0)
    hh = hh.reshape(n, -1)

    med_hh = np.median(hh, axis=1, keepdims=True)
    mad_hh = np.median(np.abs(hh - med_hh), axis=1)
    return MAD_PARA_SIGMA * mad_hh.astype(np.float64)


def _score_reamostragem_lote(
    blocos: np.ndarray,
    janela: np.ndarray,
    mascara_hp: np.ndarray,
) -> np.ndarray:
    """Versão em lote de `_calcular_score_reamostragem`.

    O Sobel continua sendo aplicado bloco a bloco (preserva o tratamento de borda do original);
    as FFTs e estatísticas são vetorizadas, em lotes de `LOTE_JANELAS`.
    """
    n = blocos.shape[0]
    saida = np.zeros(n, dtype=np.float64)
    if not mascara_hp.any():
        return saida

    d2 = np.empty(blocos.shape, dtype=np.float32)
    for i in range(n):
        d2x = cv2.Sobel(blocos[i], cv2.CV_32F, 2, 0, ksize=3)
        d2y = cv2.Sobel(blocos[i], cv2.CV_32F, 0, 2, ksize=3)
        d2[i] = np.hypot(d2x, d2y)

    for ini in range(0, n, LOTE_JANELAS):
        fim = min(ini + LOTE_JANELAS, n)
        fft = np.fft.fftshift(np.fft.fft2(d2[ini:fim] * janela, axes=(-2, -1)), axes=(-2, -1))
        valores_hp = np.log1p(np.abs(fft))[:, mascara_hp]
        pico = valores_hp.max(axis=1)
        base = np.median(valores_hp, axis=1)
        saida[ini:fim] = pico / (base + EPS)
    return saida


def _z_robusto(valores: np.ndarray, validos: np.ndarray) -> np.ndarray:
    """Escore z robusto via mediana/MAD, usando só blocos válidos quando houver algum."""
    valores = np.asarray(valores, dtype=np.float64)
    validos = np.asarray(validos, dtype=bool)
    base = valores[validos] if validos.any() else valores
    mediana = float(np.median(base))
    mad = float(np.median(np.abs(base - mediana)))
    return (valores - mediana) / (MAD_PARA_SIGMA * mad + EPS)


def _normalizar_z_mad(df: pd.DataFrame, col_valor: str, col_z: str) -> pd.DataFrame:
    """Calcula escore z robusto via MAD usando apenas blocos válidos quando possível."""
    df[col_z] = _z_robusto(df[col_valor].to_numpy(dtype=float), df["bloco_valido"].to_numpy(dtype=bool))
    return df


def _analisar_imagem(
    gray: np.ndarray,
    block_size: int,
    step: int,
    janela: np.ndarray,
    mascara_hp: np.ndarray,
    var_minima: float,
) -> dict:
    """Calcula as métricas de todas as janelas de uma imagem (ordem: linha da grade, depois coluna)."""
    janelas = sliding_window_view(gray, (block_size, block_size))[::step, ::step]
    n_rows, n_cols = janelas.shape[:2]
    blocos = np.ascontiguousarray(janelas.reshape(n_rows * n_cols, block_size, block_size))

    textura_var = blocos.astype(np.float64).var(axis=(1, 2))
    ruido_mad = _ruido_mad_haar_hh_lote(blocos)
    pico_ream = _score_reamostragem_lote(blocos, janela, mascara_hp)
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "textura_var": textura_var,
        "bloco_valido": textura_var >= var_minima,
        "ruido_mad": ruido_mad,
        "pico_reamostragem": pico_ream,
    }


# ----------------------------------------------------------------------------
# E/S
# ----------------------------------------------------------------------------
def _ler_cinza(caminho: Path) -> np.ndarray | None:
    """Lê em tons de cinza sem depender de caminho ASCII (cv2.imread falha com acentos no Windows).

    Ignora a orientação EXIF: a análise forense deve ver os pixels como o sensor os gravou.
    """
    try:
        dados = np.fromfile(str(caminho), dtype=np.uint8)
    except OSError:
        return None
    if dados.size == 0:
        return None
    return cv2.imdecode(dados, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)


def _salvar_png(caminho: Path, imagem: np.ndarray) -> bool:
    ok, buf = cv2.imencode(".png", imagem)
    if not ok:
        return False
    buf.tofile(str(caminho))
    return True


def _tabelas_imagem(
    nome: str,
    label: str,
    analise: dict,
    step: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_rows, n_cols = analise["n_rows"], analise["n_cols"]
    r_idx, c_idx = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    validos = analise["bloco_valido"]
    meta = {
        "image_id": nome,
        "label": label,
        "win_r": r_idx.ravel(),
        "win_c": c_idx.ravel(),
        "y0": r_idx.ravel() * step,
        "x0": c_idx.ravel() * step,
        "textura_var": analise["textura_var"],
        "bloco_valido": validos,
    }
    df_ruido = pd.DataFrame({
        **meta,
        "ruido_mad": analise["ruido_mad"],
        "z_ruido": _z_robusto(analise["ruido_mad"], validos),
    })[COLUNAS_RUIDO]
    df_ream = pd.DataFrame({
        **meta,
        "pico_reamostragem": analise["pico_reamostragem"],
        "z_reamostragem": _z_robusto(analise["pico_reamostragem"], validos),
    })[COLUNAS_REAMOSTRAGEM]
    return df_ruido, df_ream


def _concatenar(tabelas: list[pd.DataFrame], colunas: list[str]) -> pd.DataFrame:
    if not tabelas:
        return pd.DataFrame(columns=colunas)
    return pd.concat(tabelas, ignore_index=True)[colunas]


def rodar_analise_frequencia(
    block_size: int = 64,
    step: int = 32,
    raio_corte: int = 12,
    var_minima: float = 25.0,
    salvar_mapas: bool = True,
    data_dir: Path | None = None,
    maps_dir: Path | None = None,
    features_dir: Path | None = None,
):
    if block_size < 16:
        raise ValueError("O parâmetro 'block_size' deve ser >= 16 para análise espectral útil.")
    if step <= 0 or step > block_size:
        raise ValueError("O parâmetro 'step' deve ser > 0 e <= block_size.")

    cy, cx = block_size // 2, block_size // 2
    raio_maximo = float(np.hypot(cy, cx))
    if raio_corte <= 0 or raio_corte >= raio_maximo:
        raise ValueError(
            f"O parâmetro 'raio_corte' ({raio_corte}) deve ser > 0 e < {raio_maximo:.2f} "
            f"para block_size={block_size}."
        )

    tempo_inicio_total = time.perf_counter()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    columbia_dir = Path(data_dir) if data_dir is not None else project_root / "data" / "columbia"
    results_dir = project_root / "analysis_results"
    maps_path = Path(maps_dir) if maps_dir is not None else results_dir / "maps" / "frequency"
    features_path = Path(features_dir) if features_dir is not None else results_dir / "features"

    maps_path.mkdir(parents=True, exist_ok=True)
    features_path.mkdir(parents=True, exist_ok=True)

    fontes = [
        ("4cam_auth", columbia_dir / "4cam_auth"),
        ("4cam_splc", columbia_dir / "4cam_splc"),
    ]

    arquivos_por_fonte = []
    total_imagens = 0
    for label, pasta in fontes:
        if not pasta.is_dir():
            print(f"[Frequência] Aviso: pasta não encontrada -> {pasta}", flush=True)
            continue
        arquivos = sorted(
            arquivo
            for arquivo in pasta.rglob("*")
            if arquivo.is_file() and arquivo.suffix.lower() in EXTENSOES_IMAGEM
        )
        # Os CSVs são chaveados por (image_id=nome do arquivo, label): nomes repetidos em
        # subpastas diferentes colidiriam silenciosamente nas etapas seguintes.
        nomes = pd.Series([a.name for a in arquivos])
        repetidos = sorted(nomes[nomes.duplicated()].unique())
        if repetidos:
            raise ValueError(
                f"Nomes de arquivo repetidos em '{label}' (ex.: {repetidos[:5]}); "
                "renomeie para que cada imagem tenha um nome único."
            )
        arquivos_por_fonte.append((label, arquivos))
        total_imagens += len(arquivos)
        if salvar_mapas:
            (maps_path / label).mkdir(parents=True, exist_ok=True)

    if total_imagens == 0:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em {columbia_dir} (4cam_auth / 4cam_splc).")

    y, x = np.ogrid[:block_size, :block_size]
    mascara_hp = ((y - cy) ** 2 + (x - cx) ** 2) >= (raio_corte ** 2)
    janela = np.outer(np.hanning(block_size), np.hanning(block_size))

    tabelas_ruido: list[pd.DataFrame] = []
    tabelas_ream: list[pd.DataFrame] = []
    ignoradas: list[dict] = []
    processadas = 0
    inicio_lote = time.perf_counter()

    def reportar_progresso() -> None:
        nonlocal inicio_lote
        if processadas % 50 != 0:
            return
        tempo_lote = time.perf_counter() - inicio_lote
        print(
            f"[Frequência] Progresso: {processadas}/{total_imagens} imagens; "
            f"últimas 50: {tempo_lote:.2f}s total, "
            f"{tempo_lote / 50:.2f}s/imagem em média.",
            flush=True,
        )
        inicio_lote = time.perf_counter()

    for label, arquivos in arquivos_por_fonte:
        for img_path in arquivos:
            processadas += 1

            img = _ler_cinza(img_path)
            if img is None:
                ignoradas.append({"image_id": img_path.name, "label": label, "motivo": "falha_leitura"})
                reportar_progresso()
                continue

            gray = img.astype(np.float32)
            h, w = gray.shape
            if h < block_size or w < block_size:
                ignoradas.append({
                    "image_id": img_path.name,
                    "label": label,
                    "motivo": f"menor_que_block_size ({w}x{h})",
                })
                reportar_progresso()
                continue

            analise = _analisar_imagem(gray, block_size, step, janela, mascara_hp, var_minima)
            df_ruido_img, df_ream_img = _tabelas_imagem(img_path.name, label, analise, step)
            tabelas_ruido.append(df_ruido_img)
            tabelas_ream.append(df_ream_img)

            if salvar_mapas:
                n_rows, n_cols = analise["n_rows"], analise["n_cols"]
                grade_mad = analise["ruido_mad"].reshape(n_rows, n_cols).astype(np.float32)
                grade_ream = analise["pico_reamostragem"].reshape(n_rows, n_cols).astype(np.float32)

                vis_ruido = cv2.normalize(grade_mad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                vis_ruido = cv2.applyColorMap(
                    cv2.resize(vis_ruido, (w, h), interpolation=cv2.INTER_LINEAR),
                    cv2.COLORMAP_INFERNO,
                )

                vis_ream = cv2.normalize(grade_ream, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                vis_ream = cv2.applyColorMap(
                    cv2.resize(vis_ream, (w, h), interpolation=cv2.INTER_LINEAR),
                    cv2.COLORMAP_MAGMA,
                )

                orig_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                painel = cv2.hconcat([orig_bgr, vis_ruido, vis_ream])

                out_mapa = maps_path / label / f"{img_path.stem}_freq.png"
                out_mapa.parent.mkdir(parents=True, exist_ok=True)
                if not _salvar_png(out_mapa, painel):
                    print(f"[Frequência] Aviso: não foi possível salvar o mapa {out_mapa}", flush=True)

            reportar_progresso()

    df_ruido = _concatenar(tabelas_ruido, COLUNAS_RUIDO)
    df_reamostragem = _concatenar(tabelas_ream, COLUNAS_REAMOSTRAGEM)

    csv_ruido = features_path / "ruido_haar_hh.csv"
    csv_reamostragem = features_path / "reamostragem_fft.csv"
    csv_ignoradas = features_path / NOME_CSV_IGNORADAS

    df_ruido.to_csv(csv_ruido, index=False)
    df_reamostragem.to_csv(csv_reamostragem, index=False)
    if ignoradas:
        pd.DataFrame(ignoradas).to_csv(csv_ignoradas, index=False)
    elif csv_ignoradas.is_file():
        csv_ignoradas.unlink()  # remove resíduo de execução anterior

    tempo_total = time.perf_counter() - tempo_inicio_total
    n_falhas = sum(1 for r in ignoradas if r["motivo"] == "falha_leitura")
    n_pequenas = len(ignoradas) - n_falhas
    print(
        f"\n[Frequência] Concluído: {processadas}/{total_imagens} imagens em "
        f"{tempo_total:.2f}s; falhas de leitura: {n_falhas}; "
        f"menores que block_size: {n_pequenas}."
    )
    if ignoradas:
        exemplos = [f"{r['label']}/{r['image_id']}" for r in ignoradas[:5]]
        print(f"[Frequência] Aviso: {len(ignoradas)} imagens ignoradas (ex.: {exemplos}). Lista em: {csv_ignoradas}")
    return df_ruido, df_reamostragem, csv_ruido, csv_reamostragem


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa a análise de frequência.")
    parser.add_argument("--block-size", type=int, default=64, help="Tamanho da janela quadrada.")
    parser.add_argument("--step", type=int, default=32, help="Passo entre janelas.")
    parser.add_argument("--raio-corte", type=int, default=12, help="Raio de corte para altas frequências.")
    parser.add_argument("--var-minima", type=float, default=25.0, help="Variância mínima para bloco válido.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Diretório base do dataset.")
    parser.add_argument("--maps-dir", type=Path, default=None, help="Diretório de saída dos mapas.")
    parser.add_argument("--features-dir", type=Path, default=None, help="Diretório de saída dos CSVs.")
    parser.add_argument(
        "--no-maps",
        action="store_true",
        help="Não gera nem sobrescreve os mapas.",
    )
    args = parser.parse_args()

    df_r, df_a, out_r, out_a = rodar_analise_frequencia(
        block_size=args.block_size,
        step=args.step,
        raio_corte=args.raio_corte,
        var_minima=args.var_minima,
        salvar_mapas=not args.no_maps,
        data_dir=args.data_dir,
        maps_dir=args.maps_dir,
        features_dir=args.features_dir,
    )
    print(f"[Frequência] Janelas processadas: {len(df_r)}")
    print(f"[Frequência] CSV de ruído salvo em: {out_r}")
    print(f"[Frequência] CSV de reamostragem salvo em: {out_a}")