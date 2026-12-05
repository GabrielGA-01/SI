import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd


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
    eps = 1e-6
    return pico / (base + eps)


def _normalizar_z_mad(df: pd.DataFrame, col_valor: str, col_z: str) -> pd.DataFrame:
    """Calcula escore z robusto via MAD usando apenas blocos válidos quando possível."""
    base_df = df[df["bloco_valido"]]
    if base_df.empty:
        base_df = df

    mediana = float(base_df[col_valor].median())
    mad = float(np.median(np.abs(base_df[col_valor] - mediana)))
    eps = 1e-6
    df[col_z] = (df[col_valor] - mediana) / (1.4826 * mad + eps)
    return df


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
        arquivos_por_fonte.append((label, arquivos))
        total_imagens += len(arquivos)
        if salvar_mapas:
            (maps_path / label).mkdir(parents=True, exist_ok=True)

    y, x = np.ogrid[:block_size, :block_size]
    mascara_hp = ((y - cy) ** 2 + (x - cx) ** 2) >= (raio_corte ** 2)
    janela = np.outer(np.hanning(block_size), np.hanning(block_size))

    registros_ruido = []
    registros_reamostragem = []
    processadas = 0
    falhas_leitura = 0
    imagens_pequenas = 0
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

            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                falhas_leitura += 1
                reportar_progresso()
                continue

            gray = img.astype(np.float32)
            h, w = gray.shape
            if h < block_size or w < block_size:
                imagens_pequenas += 1
                reportar_progresso()
                continue

            posicoes_y = list(range(0, h - block_size + 1, step))
            posicoes_x = list(range(0, w - block_size + 1, step))

            n_rows = len(posicoes_y)
            n_cols = len(posicoes_x)

            grade_mad = np.zeros((n_rows, n_cols), dtype=np.float32)
            grade_ream = np.zeros((n_rows, n_cols), dtype=np.float32)

            linhas_ruido_img = []
            linhas_ream_img = []

            for r_idx, r0 in enumerate(posicoes_y):
                r1 = r0 + block_size
                for c_idx, c0 in enumerate(posicoes_x):
                    c1 = c0 + block_size

                    bloco = gray[r0:r1, c0:c1]
                    textura_var = float(np.var(bloco))
                    bloco_valido = textura_var >= var_minima

                    ruido_mad = _ruido_mad_haar_hh(bloco)
                    pico_ream = _calcular_score_reamostragem(bloco, janela, mascara_hp)

                    grade_mad[r_idx, c_idx] = ruido_mad
                    grade_ream[r_idx, c_idx] = pico_ream

                    meta_base = {
                        "image_id": img_path.name,
                        "label": label,
                        "win_r": r_idx,
                        "win_c": c_idx,
                        "y0": r0,
                        "x0": c0,
                        "textura_var": textura_var,
                        "bloco_valido": bloco_valido,
                    }

                    linhas_ruido_img.append({
                        **meta_base,
                        "ruido_mad": ruido_mad,
                    })
                    linhas_ream_img.append({
                        **meta_base,
                        "pico_reamostragem": pico_ream,
                    })

            df_ruido_img = _normalizar_z_mad(
                pd.DataFrame(linhas_ruido_img, columns=COLUNAS_RUIDO[:-1]),
                col_valor="ruido_mad",
                col_z="z_ruido",
            )
            df_ream_img = _normalizar_z_mad(
                pd.DataFrame(linhas_ream_img, columns=COLUNAS_REAMOSTRAGEM[:-1]),
                col_valor="pico_reamostragem",
                col_z="z_reamostragem",
            )

            registros_ruido.extend(df_ruido_img.to_dict("records"))
            registros_reamostragem.extend(df_ream_img.to_dict("records"))

            if salvar_mapas:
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
                cv2.imwrite(str(out_mapa), painel)

            reportar_progresso()

    df_ruido = pd.DataFrame(registros_ruido, columns=COLUNAS_RUIDO)
    df_reamostragem = pd.DataFrame(registros_reamostragem, columns=COLUNAS_REAMOSTRAGEM)

    csv_ruido = features_path / "ruido_haar_hh.csv"
    csv_reamostragem = features_path / "reamostragem_fft.csv"

    df_ruido.to_csv(csv_ruido, index=False)
    df_reamostragem.to_csv(csv_reamostragem, index=False)

    tempo_total = time.perf_counter() - tempo_inicio_total
    print(
        f"\n[Frequência] Concluído: {processadas}/{total_imagens} imagens em "
        f"{tempo_total:.2f}s; falhas de leitura: {falhas_leitura}; "
        f"menores que block_size: {imagens_pequenas}."
    )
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