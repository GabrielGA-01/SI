"""Análise mista: halo de bordas (gradiente) e PRNU (resíduo de sensor) por janela.

Referência PRNU
---------------
A referência de cada resolução é a média dos resíduos das imagens AUTÊNTICAS daquela resolução.
Para que a correlação não dependa do rótulo, TODA imagem é comparada a uma referência feita de
exatamente (n_aut - 1) imagens autênticas que NÃO incluem a própria imagem:

  * autêntica X     -> (soma - resíduo(X)) / (n_aut - 1)      (leave-one-out)
  * adulterada      -> (soma - resíduo(primeira autêntica)) / (n_aut - 1)

Sem isso, a autêntica fazia parte da própria referência (correlação inflada) e a adulterada não:
em um teste com classes estatisticamente idênticas, o `prnu_corr` separava as classes com AUC 1.0.
O número de imagens na referência é igual nas duas classes para que o ruído da referência também
não distinga os rótulos.
"""

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd


EXTENSOES_IMAGEM = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

COLUNAS_BORDAS = [
    "image_id",
    "label",
    "win_r",
    "win_c",
    "y0",
    "x0",
    "textura_var",
    "bloco_valido",
    "borda_halo",
    "z_borda",
]

COLUNAS_PRNU = [
    "image_id",
    "label",
    "win_r",
    "win_c",
    "y0",
    "x0",
    "textura_var",
    "bloco_valido",
    "prnu_rms",
    "prnu_corr",
    "z_prnu_rms",
    "z_prnu_corr_anomalia",
]

LABEL_AUTENTICA = "4cam_auth"
NOME_CSV_IGNORADAS = "imagens_ignoradas_mista.csv"
MAD_PARA_SIGMA = 1.4826


# ----------------------------------------------------------------------------
# Métricas por bloco (implementações de referência, usadas também nos testes)
# ----------------------------------------------------------------------------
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
    escala = MAD_PARA_SIGMA * mad + 1e-6
    return (residuo - med) / escala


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


# ----------------------------------------------------------------------------
# Métricas em todas as janelas de uma vez (imagem integral, O(1) por janela)
# ----------------------------------------------------------------------------
def _posicoes(h: int, w: int, block_size: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.arange(0, h - block_size + 1, step),
        np.arange(0, w - block_size + 1, step),
    )


def _somas_janelas(arr: np.ndarray, block_size: int, step: int) -> np.ndarray:
    """Soma de `arr` em cada janela (n_rows, n_cols), via imagem integral em float64."""
    h, w = arr.shape
    ii = cv2.integral(np.ascontiguousarray(arr, dtype=np.float64), sdepth=cv2.CV_64F)
    rs, cs = _posicoes(h, w, block_size, step)
    r1, c1 = rs + block_size, cs + block_size
    return ii[np.ix_(r1, c1)] - ii[np.ix_(rs, c1)] - ii[np.ix_(r1, cs)] + ii[np.ix_(rs, cs)]


def _variancia_janelas(gray: np.ndarray, block_size: int, step: int) -> np.ndarray:
    n = float(block_size * block_size)
    g = gray.astype(np.float64)
    media = _somas_janelas(g, block_size, step) / n
    media_quad = _somas_janelas(g * g, block_size, step) / n
    return np.maximum(media_quad - media ** 2, 0.0)


def _rms_janelas(res: np.ndarray, block_size: int, step: int) -> np.ndarray:
    n = float(block_size * block_size)
    r = res.astype(np.float64)
    return np.sqrt(np.maximum(_somas_janelas(r * r, block_size, step) / n, 0.0))


def _correlacao_janelas(res: np.ndarray, ref: np.ndarray, block_size: int, step: int) -> np.ndarray:
    """Versão vetorizada de `_correlacao_bloco_prnu` para todas as janelas."""
    n = float(block_size * block_size)
    a = res.astype(np.float64)
    b = ref.astype(np.float64)
    s_a = _somas_janelas(a, block_size, step)
    s_b = _somas_janelas(b, block_size, step)
    s_aa = _somas_janelas(a * a, block_size, step)
    s_bb = _somas_janelas(b * b, block_size, step)
    s_ab = _somas_janelas(a * b, block_size, step)

    cov = s_ab - s_a * s_b / n
    denom = np.sqrt(np.maximum(s_aa - s_a ** 2 / n, 0.0)) * np.sqrt(np.maximum(s_bb - s_b ** 2 / n, 0.0))
    fraco = denom < 1e-6
    return np.where(fraco, 0.0, cov / np.where(fraco, 1.0, denom))


# ----------------------------------------------------------------------------
# Referência PRNU
# ----------------------------------------------------------------------------
def _normalizar_referencia(soma: np.ndarray, n_ref: int) -> np.ndarray | None:
    """Média dos `n_ref` resíduos somados, sem média e com norma unitária (None se degenerada)."""
    ref = soma / float(n_ref)
    ref = ref - float(np.mean(ref))
    norma = float(np.linalg.norm(ref))
    if norma < 1e-6:
        return None
    return ref / norma


# ----------------------------------------------------------------------------
# Imagem
# ----------------------------------------------------------------------------
def _ler_imagem(caminho: Path) -> np.ndarray | None:
    """Lê a imagem como está, sem depender de caminho ASCII (cv2.imread falha com acentos no Windows)."""
    try:
        dados = np.fromfile(str(caminho), dtype=np.uint8)
    except OSError:
        return None
    if dados.size == 0:
        return None
    return cv2.imdecode(dados, cv2.IMREAD_UNCHANGED)


def _salvar_png(caminho: Path, imagem: np.ndarray) -> bool:
    ok, buf = cv2.imencode(".png", imagem)
    if not ok:
        return False
    buf.tofile(str(caminho))
    return True


def _para_u8(img: np.ndarray) -> np.ndarray:
    """Converte para 8 bits sem alterar o contraste das imagens que já são 8 bits.

    O original esticava SEMPRE o histograma por min/max; isso mudava `textura_var` (e portanto
    `bloco_valido`, que usa limiar absoluto) e o gradiente conforme o contraste de cada imagem.
    """
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return cv2.convertScaleAbs(img, alpha=1.0 / 257.0)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _para_cinza_u8(img: np.ndarray) -> np.ndarray:
    """Tons de cinza de 8 bits a partir de 1, 2 (cinza+alfa), 3 (BGR) ou 4 (BGRA) canais."""
    u8 = _para_u8(img)
    if u8.ndim == 2:
        return u8
    canais = u8.shape[2]
    if canais in (1, 2):
        return np.ascontiguousarray(u8[:, :, 0])
    if canais == 3:
        return cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(u8, cv2.COLOR_BGRA2GRAY)


def _tabela_janelas(nome: str, label: str, rs: np.ndarray, cs: np.ndarray, var: np.ndarray, var_minima: float):
    n_rows, n_cols = len(rs), len(cs)
    r_idx, c_idx = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    r_idx, c_idx = r_idx.ravel(), c_idx.ravel()
    var = var.ravel()
    return {
        "image_id": nome,
        "label": label,
        "win_r": r_idx,
        "win_c": c_idx,
        "y0": rs[r_idx],
        "x0": cs[c_idx],
        "textura_var": var,
        "bloco_valido": var >= var_minima,
    }


def _normalizar_z_mad(
    df: pd.DataFrame,
    col_valor: str,
    col_z: str,
    usar_abs_desvio: bool = False,
) -> pd.DataFrame:
    """Calcula escore z robusto via MAD (por imagem) usando apenas blocos válidos quando possível."""
    base_df = df[df["bloco_valido"]]
    if base_df.empty:
        base_df = df

    serie_base = base_df[col_valor].dropna()
    if serie_base.empty:
        df[col_z] = np.nan
        return df

    mediana = float(serie_base.median())
    mad = float(np.median(np.abs(serie_base - mediana)))
    eps = 1e-6

    vals = df[col_valor]
    if usar_abs_desvio:
        numerador = (vals - mediana).abs()
    else:
        numerador = vals - mediana

    # Preserva NaN quando o valor original é ausente (ex.: sem referência PRNU)
    df[col_z] = numerador / (MAD_PARA_SIGMA * mad + eps)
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
    min_imagens_referencia: int = 2,
):
    # Limite heurístico prático para estabilidade de janelas/filtros; validar empiricamente
    if block_size < 16:
        raise ValueError("O parâmetro 'block_size' deve ser >= 16 para análise em janelas.")
    if step <= 0 or step > block_size:
        raise ValueError("O parâmetro 'step' deve ser > 0 e <= block_size.")
    if margem_halo <= 0:
        raise ValueError("O parâmetro 'margem_halo' deve ser > 0 para comparar com a vizinhança.")
    if min_imagens_referencia < 2:
        raise ValueError("O parâmetro 'min_imagens_referencia' deve ser >= 2.")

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
        (LABEL_AUTENTICA, columbia_dir / LABEL_AUTENTICA),
        ("4cam_splc", columbia_dir / "4cam_splc"),
    ]

    arquivos_por_fonte = []
    total_imagens = 0
    for label, pasta in fontes:
        if not pasta.is_dir():
            print(f"[Mista] Aviso: pasta não encontrada -> {pasta}", flush=True)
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

    # ------------------------------------------------------------------
    # 1ª passagem: soma dos resíduos das imagens AUTÊNTICAS por resolução
    # ------------------------------------------------------------------
    soma_por_shape: dict[tuple[int, int], np.ndarray] = {}
    contagem_por_shape: dict[tuple[int, int], int] = {}
    primeira_por_shape: dict[tuple[int, int], np.ndarray] = {}
    falhas_primeira_passagem: dict[Path, str] = {}
    inicio_lote = time.perf_counter()
    n_autenticas = 0

    for label, arquivos in arquivos_por_fonte:
        if label != LABEL_AUTENTICA:
            continue
        for img_path in arquivos:
            n_autenticas += 1
            if n_autenticas % 50 == 0:
                tempo_lote = time.perf_counter() - inicio_lote
                print(
                    f"[Mista] Referência PRNU: {n_autenticas} autênticas lidas; "
                    f"últimas 50: {tempo_lote:.2f}s ({tempo_lote / 50:.2f}s/imagem).",
                    flush=True,
                )
                inicio_lote = time.perf_counter()

            img = _ler_imagem(img_path)
            if img is None:
                falhas_primeira_passagem[img_path] = "falha ao ler"
                continue
            gray = _para_cinza_u8(img)
            if gray.shape[0] < block_size or gray.shape[1] < block_size:
                falhas_primeira_passagem[img_path] = "menor que block_size"
                continue

            residuo = _extrair_residuo_prnu(gray.astype(np.float32))
            shape = residuo.shape
            if shape in soma_por_shape:
                soma_por_shape[shape] += residuo
                contagem_por_shape[shape] += 1
            else:
                soma_por_shape[shape] = residuo.astype(np.float64)
                contagem_por_shape[shape] = 1
                primeira_por_shape[shape] = residuo.copy()

    # ------------------------------------------------------------------
    # 2ª passagem: análise por imagem
    # ------------------------------------------------------------------
    cache_ref_adulteradas: dict[tuple[int, int], np.ndarray | None] = {}
    tabelas_bordas: list[pd.DataFrame] = []
    tabelas_prnu: list[pd.DataFrame] = []
    ignoradas: list[dict] = []
    total_por_label: dict[str, int] = {}
    sem_ref_por_label: dict[str, int] = {}
    processadas = 0
    inicio_lote = time.perf_counter()

    def reportar_analise() -> None:
        nonlocal inicio_lote
        if processadas % 50 != 0:
            return
        tempo_lote = time.perf_counter() - inicio_lote
        print(
            f"[Mista] Progresso: {processadas}/{total_imagens} imagens; "
            f"últimas 50: {tempo_lote:.2f}s total, "
            f"{tempo_lote / 50:.2f}s/imagem em média.",
            flush=True,
        )
        inicio_lote = time.perf_counter()

    for label, arquivos in arquivos_por_fonte:
        for img_path in arquivos:
            processadas += 1

            motivo = falhas_primeira_passagem.get(img_path)
            gray_u8 = None
            if motivo is None:
                img = _ler_imagem(img_path)
                if img is None:
                    motivo = "falha ao ler"
                else:
                    gray_u8 = _para_cinza_u8(img)
                    if gray_u8.shape[0] < block_size or gray_u8.shape[1] < block_size:
                        motivo = "menor que block_size"
            if motivo is not None:
                ignoradas.append({"image_id": img_path.name, "label": label, "motivo": motivo})
                reportar_analise()
                continue

            gray_f32 = gray_u8.astype(np.float32)
            h, w = gray_f32.shape
            residuo_prnu = _extrair_residuo_prnu(gray_f32)

            # Referência com (n_aut - 1) autênticas, sem incluir a própria imagem (ver docstring do módulo)
            shape = (h, w)
            n_ref = contagem_por_shape.get(shape, 0) - 1
            ref_prnu = None
            if n_ref >= min_imagens_referencia:
                if label == LABEL_AUTENTICA:
                    ref_prnu = _normalizar_referencia(soma_por_shape[shape] - residuo_prnu, n_ref)
                else:
                    if shape not in cache_ref_adulteradas:
                        cache_ref_adulteradas[shape] = _normalizar_referencia(
                            soma_por_shape[shape] - primeira_por_shape[shape], n_ref
                        )
                    ref_prnu = cache_ref_adulteradas[shape]

            total_por_label[label] = total_por_label.get(label, 0) + 1
            if ref_prnu is None:
                sem_ref_por_label[label] = sem_ref_por_label.get(label, 0) + 1

            gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = np.hypot(gx, gy)

            rs, cs = _posicoes(h, w, block_size, step)
            n_rows, n_cols = len(rs), len(cs)

            var = _variancia_janelas(gray_f32, block_size, step)
            prnu_rms = _rms_janelas(residuo_prnu, block_size, step)
            if ref_prnu is not None:
                prnu_corr = _correlacao_janelas(residuo_prnu, ref_prnu, block_size, step)
            else:
                prnu_corr = np.full((n_rows, n_cols), np.nan)

            borda = np.empty(n_rows * n_cols, dtype=np.float64)
            k = 0
            for r0 in rs:
                for c0 in cs:
                    borda[k] = _calcular_borda_halo(
                        grad_mag, int(r0), int(r0) + block_size, int(c0), int(c0) + block_size,
                        margem_halo=margem_halo,
                    )
                    k += 1

            meta = _tabela_janelas(img_path.name, label, rs, cs, var, var_minima)
            df_bordas_img = _normalizar_z_mad(
                pd.DataFrame({**meta, "borda_halo": borda})[COLUNAS_BORDAS[:-1]],
                col_valor="borda_halo",
                col_z="z_borda",
                usar_abs_desvio=False,
            )
            df_prnu_img = pd.DataFrame({
                **meta,
                "prnu_rms": prnu_rms.ravel(),
                "prnu_corr": prnu_corr.ravel(),
            })[COLUNAS_PRNU[:-2]]
            df_prnu_img = _normalizar_z_mad(df_prnu_img, "prnu_rms", "z_prnu_rms", usar_abs_desvio=False)
            df_prnu_img = _normalizar_z_mad(df_prnu_img, "prnu_corr", "z_prnu_corr_anomalia", usar_abs_desvio=True)

            tabelas_bordas.append(df_bordas_img)
            tabelas_prnu.append(df_prnu_img)

            if salvar_mapas:
                grade_borda = borda.reshape(n_rows, n_cols).astype(np.float32)
                grade_prnu_rms = prnu_rms.astype(np.float32)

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
                if not _salvar_png(out_mapa, painel):
                    print(f"[Mista] Aviso: não foi possível salvar o mapa {out_mapa}", flush=True)

            reportar_analise()

    def _concatenar(tabelas: list[pd.DataFrame], colunas: list[str]) -> pd.DataFrame:
        if not tabelas:
            return pd.DataFrame(columns=colunas)
        return pd.concat(tabelas, ignore_index=True)[colunas]

    df_bordas = _concatenar(tabelas_bordas, COLUNAS_BORDAS)
    df_prnu = _concatenar(tabelas_prnu, COLUNAS_PRNU)

    csv_bordas = features_path / "bordas_halo.csv"
    csv_prnu = features_path / "ruido_prnu.csv"
    csv_ignoradas = features_path / NOME_CSV_IGNORADAS

    df_bordas.to_csv(csv_bordas, index=False)
    df_prnu.to_csv(csv_prnu, index=False)
    if ignoradas:
        pd.DataFrame(ignoradas).to_csv(csv_ignoradas, index=False)
    elif csv_ignoradas.is_file():
        csv_ignoradas.unlink()  # remove resíduo de execução anterior

    tempo_total = time.perf_counter() - tempo_inicio_total
    por_motivo: dict[str, int] = {}
    for r in ignoradas:
        por_motivo[r["motivo"]] = por_motivo.get(r["motivo"], 0) + 1
    detalhes_ignoradas = ", ".join(f"{m}: {q}" for m, q in por_motivo.items()) or "nenhuma"
    print(
        f"\n[Mista] Concluído: {processadas}/{total_imagens} imagens processadas "
        f"em {tempo_total:.2f}s; ignoradas: {detalhes_ignoradas}."
    )
    if ignoradas:
        exemplos = [f"{r['label']}/{r['image_id']}" for r in ignoradas[:5]]
        print(f"[Mista] Aviso: {len(ignoradas)} imagens ignoradas (ex.: {exemplos}). Lista em: {csv_ignoradas}")

    # A ausência de referência vira `tem_ref_prnu = 0` no pré-processamento; se ela for mais comum
    # em uma classe do que na outra, essa feature vira um atalho para o rótulo.
    resumo_ref = {
        lab: f"{sem_ref_por_label.get(lab, 0)}/{tot} sem referência"
        for lab, tot in total_por_label.items()
    }
    print(f"[Mista] Referência PRNU por rótulo: {resumo_ref}")
    fracs = {lab: sem_ref_por_label.get(lab, 0) / tot for lab, tot in total_por_label.items() if tot}
    if len(fracs) > 1 and max(fracs.values()) - min(fracs.values()) > 0.05:
        print(
            "[Mista] Aviso: a fração de imagens sem referência PRNU difere entre os rótulos; "
            "considere remover 'tem_ref_prnu' (--drop-cols tem_ref_prnu)."
        )
    return df_bordas, df_prnu, csv_bordas, csv_prnu


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa a análise mista.")
    parser.add_argument("--block-size", type=int, default=64, help="Tamanho da janela quadrada.")
    parser.add_argument("--step", type=int, default=32, help="Passo entre janelas.")
    parser.add_argument("--margem-halo", type=int, default=12, help="Margem externa para análise de halo.")
    parser.add_argument("--var-minima", type=float, default=25.0, help="Variância mínima para bloco válido.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Diretório base do dataset.")
    parser.add_argument("--maps-dir", type=Path, default=None, help="Diretório de saída dos mapas.")
    parser.add_argument("--features-dir", type=Path, default=None, help="Diretório de saída dos CSVs.")
    parser.add_argument(
        "--min-imagens-referencia",
        type=int,
        default=2,
        help="Mínimo de imagens autênticas (por resolução) na referência PRNU.",
    )
    parser.add_argument(
        "--no-maps",
        action="store_true",
        help="Não gera nem sobrescreve os mapas.",
    )
    args = parser.parse_args()

    df_b, df_p, out_b, out_p = rodar_analise_mista(
        block_size=args.block_size,
        step=args.step,
        margem_halo=args.margem_halo,
        var_minima=args.var_minima,
        salvar_mapas=not args.no_maps,
        data_dir=args.data_dir,
        maps_dir=args.maps_dir,
        features_dir=args.features_dir,
        min_imagens_referencia=args.min_imagens_referencia,
    )
    print(f"[Mista] Janelas processadas: {len(df_b)}")
    print(f"[Mista] CSV de bordas/halo salvo em: {out_b}")
    print(f"[Mista] CSV de PRNU salvo em: {out_p}")