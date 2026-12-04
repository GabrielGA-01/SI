import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd


def _calcular_borda_halo(
    grad_mag: np.ndarray,
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    margem_halo: int = 12,
) -> float:
    """Mede concentração de gradiente/halo na janela em relação à vizinhança externa."""
    h, w = grad_mag.shape
    janela_grad = grad_mag[r0:r1, c0:c1]
    if janela_grad.size == 0:
        return 0.0

    pico_janela = float(np.percentile(janela_grad, 90))

    er0 = max(0, r0 - margem_halo)
    er1 = min(h, r1 + margem_halo)
    ec0 = max(0, c0 - margem_halo)
    ec1 = min(w, c1 + margem_halo)

    mascara_anel = np.ones((er1 - er0, ec1 - ec0), dtype=bool)
    ir0, ir1 = r0 - er0, r1 - er0
    ic0, ic1 = c0 - ec0, c1 - ec0
    mascara_anel[ir0:ir1, ic0:ic1] = False

    anel_vals = grad_mag[er0:er1, ec0:ec1][mascara_anel]
    base_anel = float(np.median(janela_grad)) if anel_vals.size == 0 else float(np.median(anel_vals))

    eps = 1e-6
    return pico_janela / (base_anel + eps)


def _extrair_residuo_prnu(gray_f32: np.ndarray) -> np.ndarray:
    """Extrai resíduo de alta frequência associado ao padrão do sensor via filtro de ruído."""
    # Filtro bilateral preserva bordas estruturais melhor que blur gaussiano simples
    suavizado = cv2.bilateralFilter(gray_f32, d=5, sigmaColor=15.0, sigmaSpace=3.0)
    residuo = gray_f32 - suavizado
    med = float(np.median(residuo))
    mad = float(np.median(np.abs(residuo - med)))
    escala = 1.4826 * mad + 1e-6
    return (residuo - med) / escala


def _estimar_referencia_prnu(residuos: list[np.ndarray]) -> np.ndarray | None:
    """Estima assinatura PRNU média por tamanho de imagem quando há múltiplas amostras."""
    if len(residuos) < 2:
        return None

    shape_alvo = residuos[0].shape
    compativeis = [r for r in residuos if r.shape == shape_alvo]
    if len(compativeis) < 2:
        return None

    pilha = np.stack(compativeis, axis=0).astype(np.float32)
    ref = np.mean(pilha, axis=0)
    ref -= float(np.mean(ref))
    norma = float(np.linalg.norm(ref))
    if norma < 1e-6:
        return None
    return ref / norma


def _correlacao_bloco_prnu(bloco_res: np.ndarray, bloco_ref: np.ndarray | None) -> float:
    """Calcula correlação normalizada entre resíduo do bloco e referência PRNU."""
    if bloco_ref is None or bloco_res.shape != bloco_ref.shape:
        return np.nan

    a = bloco_res.astype(np.float32) - float(np.mean(bloco_res))
    b = bloco_ref.astype(np.float32) - float(np.mean(bloco_ref))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-6:
        return 0.0
    return float(np.sum(a * b) / denom)


def _normalizar_z_mad(
    df: pd.DataFrame,
    col_valor: str,
    col_z: str,
    usar_abs_desvio: bool = False,
) -> pd.DataFrame:
    """Calcula escore z robusto via MAD usando apenas blocos válidos quando possível."""
    base_df = df[df["bloco_valido"]]
    if base_df.empty:
        base_df = df

    serie_base = base_df[col_valor].dropna()
    if serie_base.empty:
        df[col_z] = 0.0
        return df

    mediana = float(serie_base.median())
    mad = float(np.median(np.abs(serie_base - mediana)))
    eps = 1e-6

    if usar_abs_desvio:
        numerador = np.abs(df[col_valor].fillna(mediana) - mediana)
    else:
        numerador = df[col_valor].fillna(mediana) - mediana

    df[col_z] = numerador / (1.4826 * mad + eps)
    return df


def rodar_analise_mista(
    block_size: int = 64,
    step: int = 32,
    margem_halo: int = 12,
    var_minima: float = 25.0,
    salvar_mapas: bool = True,
    data_dir: Path | None = None,
    maps_dir: Path | None = None,
    features_dir: Path | None = None,
):
    if step <= 0 or step > block_size:
        raise ValueError("O parâmetro 'step' deve ser > 0 e <= block_size.")

    tempo_inicio_total = time.perf_counter()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    columbia_dir = Path(data_dir) if data_dir is not None else project_root / "data" / "columbia"
    results_dir = project_root / "analysis_results"
    maps_path = Path(maps_dir) if maps_dir is not None else results_dir / "maps" / "mixed"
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
            print(f"[Mista] Aviso: pasta não encontrada -> {pasta}", flush=True)
            continue
        arquivos = sorted(list(pasta.glob("*.tif")) + list(pasta.glob("*.tiff")))
        arquivos_por_fonte.append((label, arquivos))
        total_imagens += len(arquivos)
        if salvar_mapas:
            (maps_path / label).mkdir(parents=True, exist_ok=True)

    # Pré-carrega imagens válidas e resíduos PRNU por fonte para estimar referência
    dados_imagens = []
    residuos_por_label: dict[str, list[np.ndarray]] = {}
    imagens_carregadas = 0
    inicio_lote_carregamento = time.perf_counter()

    def reportar_carregamento() -> None:
        nonlocal inicio_lote_carregamento
        if imagens_carregadas % 50 != 0:
            return
        tempo_lote = time.perf_counter() - inicio_lote_carregamento
        print(
            f"[Mista] Pré-processamento PRNU: {imagens_carregadas}/{total_imagens} "
            f"imagens; últimas 50: {tempo_lote:.2f}s total, "
            f"{tempo_lote / 50:.2f}s/imagem em média.",
            flush=True,
        )
        inicio_lote_carregamento = time.perf_counter()

    for label, arquivos in arquivos_por_fonte:
        residuos_por_label.setdefault(label, [])
        for img_path in arquivos:
            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                dados_imagens.append((label, img_path, None, "falha ao ler"))
                imagens_carregadas += 1
                reportar_carregamento()
                continue

            if img.ndim == 2:
                gray_u8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            else:
                img_u8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                bgr = img_u8 if img_u8.shape[2] == 3 else cv2.cvtColor(img_u8, cv2.COLOR_BGRA2BGR)
                gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            h, w = gray_u8.shape
            if h < block_size or w < block_size:
                dados_imagens.append((label, img_path, None, "menor que block_size"))
                imagens_carregadas += 1
                reportar_carregamento()
                continue

            gray_f32 = gray_u8.astype(np.float32)
            residuo_prnu = _extrair_residuo_prnu(gray_f32)
            residuos_por_label[label].append(residuo_prnu)
            dados_imagens.append((label, img_path, (gray_u8, gray_f32, residuo_prnu), None))
            imagens_carregadas += 1
            reportar_carregamento()

    refs_prnu_por_label = {
        label: _estimar_referencia_prnu(res_list)
        for label, res_list in residuos_por_label.items()
    }

    registros_bordas = []
    registros_prnu = []
    processadas = 0
    imagens_ignoradas: dict[str, int] = {}
    inicio_lote_analise = time.perf_counter()

    def reportar_analise() -> None:
        nonlocal inicio_lote_analise
        if processadas % 50 != 0:
            return
        tempo_lote = time.perf_counter() - inicio_lote_analise
        print(
            f"[Mista] Progresso: {processadas}/{total_imagens} imagens; "
            f"últimas 50: {tempo_lote:.2f}s total, "
            f"{tempo_lote / 50:.2f}s/imagem em média.",
            flush=True,
        )
        inicio_lote_analise = time.perf_counter()

    for label, img_path, payload, motivo_skip in dados_imagens:
        processadas += 1

        if payload is None:
            motivo = motivo_skip or "motivo não informado"
            imagens_ignoradas[motivo] = imagens_ignoradas.get(motivo, 0) + 1
            reportar_analise()
            continue

        gray_u8, gray_f32, residuo_prnu = payload
        ref_prnu = refs_prnu_por_label.get(label)
        h, w = gray_f32.shape

        gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)

        posicoes_y = list(range(0, h - block_size + 1, step))
        posicoes_x = list(range(0, w - block_size + 1, step))

        n_rows = len(posicoes_y)
        n_cols = len(posicoes_x)

        grade_borda = np.zeros((n_rows, n_cols), dtype=np.float32)
        grade_prnu_rms = np.zeros((n_rows, n_cols), dtype=np.float32)

        linhas_bordas_img = []
        linhas_prnu_img = []

        for r_idx, r0 in enumerate(posicoes_y):
            r1 = r0 + block_size
            for c_idx, c0 in enumerate(posicoes_x):
                c1 = c0 + block_size

                bloco_gray = gray_f32[r0:r1, c0:c1]
                bloco_res = residuo_prnu[r0:r1, c0:c1]
                bloco_ref = ref_prnu[r0:r1, c0:c1] if ref_prnu is not None else None

                textura_var = float(np.var(bloco_gray))
                bloco_valido = textura_var >= var_minima

                borda_halo = _calcular_borda_halo(
                    grad_mag,
                    r0,
                    r1,
                    c0,
                    c1,
                    margem_halo=margem_halo,
                )
                prnu_rms = float(np.sqrt(np.mean(np.square(bloco_res))))
                prnu_corr = _correlacao_bloco_prnu(bloco_res, bloco_ref)

                grade_borda[r_idx, c_idx] = borda_halo
                grade_prnu_rms[r_idx, c_idx] = prnu_rms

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

                linhas_bordas_img.append({
                    **meta_base,
                    "borda_halo": borda_halo,
                })
                linhas_prnu_img.append({
                    **meta_base,
                    "prnu_rms": prnu_rms,
                    "prnu_corr": prnu_corr,
                })

        df_bordas_img = _normalizar_z_mad(
            pd.DataFrame(linhas_bordas_img),
            col_valor="borda_halo",
            col_z="z_borda",
            usar_abs_desvio=False,
        )

        df_prnu_img = _normalizar_z_mad(
            pd.DataFrame(linhas_prnu_img),
            col_valor="prnu_rms",
            col_z="z_prnu_rms",
            usar_abs_desvio=False,
        )
        df_prnu_img = _normalizar_z_mad(
            df_prnu_img,
            col_valor="prnu_corr",
            col_z="z_prnu_corr_anomalia",
            usar_abs_desvio=True,
        )

        registros_bordas.extend(df_bordas_img.to_dict("records"))
        registros_prnu.extend(df_prnu_img.to_dict("records"))

        if salvar_mapas:
            vis_borda = cv2.normalize(grade_borda, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            vis_borda = cv2.applyColorMap(
                cv2.resize(vis_borda, (w, h), interpolation=cv2.INTER_LINEAR),
                cv2.COLORMAP_TURBO,
            )

            vis_prnu = cv2.normalize(grade_prnu_rms, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            vis_prnu = cv2.applyColorMap(
                cv2.resize(vis_prnu, (w, h), interpolation=cv2.INTER_LINEAR),
                cv2.COLORMAP_VIRIDIS,
            )

            orig_bgr = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
            painel = cv2.hconcat([orig_bgr, vis_borda, vis_prnu])

            out_mapa = maps_path / label / f"{img_path.stem}_misto.png"
            out_mapa.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_mapa), painel)

        reportar_analise()

    df_bordas = pd.DataFrame(registros_bordas)
    df_prnu = pd.DataFrame(registros_prnu)

    csv_bordas = features_path / "bordas_halo.csv"
    csv_prnu = features_path / "ruido_prnu.csv"

    df_bordas.to_csv(csv_bordas, index=False)
    df_prnu.to_csv(csv_prnu, index=False)

    tempo_total = time.perf_counter() - tempo_inicio_total
    detalhes_ignoradas = ", ".join(
        f"{motivo}: {quantidade}" for motivo, quantidade in imagens_ignoradas.items()
    ) or "nenhuma"
    print(
        f"\n[Mista] Concluído: {processadas}/{total_imagens} imagens processadas "
        f"em {tempo_total:.2f}s; ignoradas: {detalhes_ignoradas}."
    )
    return df_bordas, df_prnu, csv_bordas, csv_prnu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa a análise mista.")
    parser.add_argument(
        "--no-maps",
        action="store_true",
        help="Não gera nem sobrescreve os mapas.",
    )
    args = parser.parse_args()

    df_b, df_p, out_b, out_p = rodar_analise_mista(
        block_size=64,
        step=32,
        salvar_mapas=not args.no_maps,
    )
    print(f"[Mista] Janelas processadas: {len(df_b)}")
    print(f"[Mista] CSV de bordas/halo salvo em: {out_b}")
    print(f"[Mista] CSV de PRNU salvo em: {out_p}")