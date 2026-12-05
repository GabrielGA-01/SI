import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd


EXTENSOES_IMAGEM = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

COLUNAS_SEGMENTOS = [
    "image_id",
    "label",
    "line_id",
    "x1",
    "y1",
    "x2",
    "y2",
    "comprimento",
    "angulo_graus",
]

COLUNAS_PONTOS_FUGA = [
    "n_linhas",
    "vp1_x",
    "vp1_y",
    "vp1_votos_comp",
    "vp2_x",
    "vp2_y",
    "vp2_votos_comp",
    "image_id",
    "label",
]


def _reta_homogenea(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """Retorna a reta normalizada ax + by + c = 0 que passa por (x1, y1) e (x2, y2)."""
    p1 = np.array([x1, y1, 1.0], dtype=np.float64)
    p2 = np.array([x2, y2, 1.0], dtype=np.float64)
    linha = np.cross(p1, p2)
    norma = np.hypot(linha[0], linha[1])
    if norma < 1e-9:
        return np.array([0.0, 0.0, 0.0], dtype=np.float64)
    return linha / norma


def _intersecao_retas(l1: np.ndarray, l2: np.ndarray) -> tuple[float, float] | None:
    """Calcula a interseção cartesiana (x, y) de duas retas homogêneas."""
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    x = float(p[0] / p[2])
    y = float(p[1] / p[2])
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return x, y


def estimar_pontos_de_fuga(
    segmentos: list[dict],
    largura_img: int,
    altura_img: int,
    limiar_dist_px: float = 8.0,
    min_angulo_par_deg: float = 5.0,
    min_ang_entre_vps_deg: float = 15.0,
    max_candidatos: int = 80,
) -> dict:
    """Estima os 2 pontos de fuga mais consistentes por consenso ponderado pelo comprimento."""
    vazio = {
        "n_linhas": len(segmentos),
        "vp1_x": np.nan,
        "vp1_y": np.nan,
        "vp1_votos_comp": 0.0,
        "vp2_x": np.nan,
        "vp2_y": np.nan,
        "vp2_votos_comp": 0.0,
    }
    if len(segmentos) < 2:
        return vazio

    segs_ord = sorted(segmentos, key=lambda s: s["comprimento"], reverse=True)[:40]

    retas = []
    angulos = []
    comprimentos = []
    for s in segs_ord:
        l = _reta_homogenea(s["x1"], s["y1"], s["x2"], s["y2"])
        if np.hypot(l[0], l[1]) < 1e-9:
            continue
        retas.append(l)
        angulos.append(float(s["angulo_graus"]))
        comprimentos.append(float(s["comprimento"]))

    if len(retas) < 2:
        return vazio

    retas_arr = np.array(retas, dtype=np.float64)
    ang_arr = np.array(angulos, dtype=np.float64)
    comp_arr = np.array(comprimentos, dtype=np.float64)

    margem_x = largura_img * 2.5
    margem_y = altura_img * 2.5

    candidatos = []
    for i in range(len(retas)):
        for j in range(i + 1, len(retas)):
            diff_ang = abs(ang_arr[i] - ang_arr[j]) % 180.0
            diff_ang = min(diff_ang, 180.0 - diff_ang)
            if diff_ang < min_angulo_par_deg:
                continue

            pt = _intersecao_retas(retas_arr[i], retas_arr[j])
            if pt is None:
                continue
            px, py = pt
            if not (-margem_x <= px <= largura_img + margem_x and -margem_y <= py <= altura_img + margem_y):
                continue

            dists = np.abs(retas_arr[:, 0] * px + retas_arr[:, 1] * py + retas_arr[:, 2])
            peso = float(comp_arr[dists <= limiar_dist_px].sum())
            candidatos.append((peso, px, py))

    if not candidatos:
        return vazio

    candidatos.sort(key=lambda item: item[0], reverse=True)

    diag = float(np.hypot(largura_img, altura_img))
    min_sep_vp2 = 0.15 * diag
    cx, cy = largura_img / 2.0, altura_img / 2.0

    escolhidos = []
    for peso, px, py in candidatos[:max_candidatos]:
        if not escolhidos:
            escolhidos.append((px, py, peso))
            continue
        x0, y0, _ = escolhidos[0]
        dist_vps = float(np.hypot(px - x0, py - y0))
        ang_vp1 = np.degrees(np.arctan2(y0 - cy, x0 - cx)) % 360.0
        ang_cand = np.degrees(np.arctan2(py - cy, px - cx)) % 360.0
        diff_vp_ang = abs(ang_vp1 - ang_cand) % 360.0
        diff_vp_ang = min(diff_vp_ang, 360.0 - diff_vp_ang)

        if dist_vps >= min_sep_vp2 and diff_vp_ang >= min_ang_entre_vps_deg:
            escolhidos.append((px, py, peso))
            break

    res = {
        "n_linhas": len(segmentos),
        "vp1_x": round(escolhidos[0][0], 2),
        "vp1_y": round(escolhidos[0][1], 2),
        "vp1_votos_comp": round(escolhidos[0][2], 2),
        "vp2_x": np.nan,
        "vp2_y": np.nan,
        "vp2_votos_comp": 0.0,
    }

    if len(escolhidos) > 1:
        res["vp2_x"] = round(escolhidos[1][0], 2)
        res["vp2_y"] = round(escolhidos[1][1], 2)
        res["vp2_votos_comp"] = round(escolhidos[1][2], 2)

    return res


def _desenhar_vp_no_overlay(
    vis: np.ndarray,
    vx: float,
    vy: float,
    cor: tuple[int, int, int],
    rotulo: str,
) -> None:
    """Desenha VP1/VP2 dentro da imagem ou indica direção/posição externa quando fora do quadro."""
    if not (np.isfinite(vx) and np.isfinite(vy)):
        return

    h, w = vis.shape[:2]
    ix, iy = int(round(vx)), int(round(vy))

    if 0 <= ix < w and 0 <= iy < h:
        cv2.circle(vis, (ix, iy), 10, cor, 2)
        cv2.putText(
            vis,
            rotulo,
            (min(ix + 12, w - 50), max(iy - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            cor,
            2,
        )
        return

    # Ponto válido fora da imagem: projeta na borda mais próxima e sinaliza coordenadas externas
    bx = min(max(ix, 10), w - 11)
    by = min(max(iy, 25), h - 11)
    cv2.drawMarker(vis, (bx, by), cor, markerType=cv2.MARKER_DIAMOND, markerSize=14, thickness=2)
    texto = f"{rotulo} (fora: {ix},{iy})"
    tx = min(max(bx + 8, 8), max(w - 190, 8))
    ty = min(max(by - 6, 20), h - 10)
    cv2.putText(vis, texto, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 2)


def analisar_geometria_imagem(img_path: Path, label: str, out_overlay: Path | None = None):
    """Extrai segmentos de reta e estima pontos de fuga (VP1 e VP2) para uma imagem."""
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return [], None, "falha ao ler"

    if img.ndim == 2:
        gray_u8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        vis = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    else:
        img_u8 = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        vis = img_u8.copy() if img_u8.shape[2] == 3 else cv2.cvtColor(img_u8, cv2.COLOR_BGRA2BGR)
        gray_u8 = cv2.cvtColor(vis, cv2.COLOR_BGR2GRAY)

    h, w = gray_u8.shape
    if h < 16 or w < 16:
        return [], None, "imagem muito pequena"

    blur = cv2.GaussianBlur(gray_u8, (5, 5), 0)
    edges = cv2.Canny(blur, threshold1=60, threshold2=150)

    linhas = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=60,
        maxLineGap=10,
    )

    segmentos = []
    if linhas is not None:
        for idx, (x1, y1, x2, y2) in enumerate(linhas.reshape(-1, 4)):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            dx = float(x2 - x1)
            dy = float(y2 - y1)
            comprimento = float(np.hypot(dx, dy))
            angulo_graus = float(np.degrees(np.arctan2(dy, dx)))

            segmentos.append({
                "image_id": img_path.name,
                "label": label,
                "line_id": idx,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "comprimento": round(comprimento, 2),
                "angulo_graus": round(angulo_graus, 2),
            })

            cv2.line(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

    vp_info = estimar_pontos_de_fuga(segmentos, largura_img=w, altura_img=h)
    vp_info["image_id"] = img_path.name
    vp_info["label"] = label

    if out_overlay is not None:
        out_overlay.parent.mkdir(parents=True, exist_ok=True)
        _desenhar_vp_no_overlay(vis, vp_info["vp1_x"], vp_info["vp1_y"], (0, 0, 255), "VP1")
        _desenhar_vp_no_overlay(vis, vp_info["vp2_x"], vp_info["vp2_y"], (255, 0, 0), "VP2")
        cv2.imwrite(str(out_overlay), vis)

    return segmentos, vp_info, None


def rodar_analise_geometria(
    data_dir: Path | None = None,
    maps_dir: Path | None = None,
    features_dir: Path | None = None,
    salvar_mapas: bool = True,
):
    tempo_inicio_total = time.perf_counter()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    columbia_dir = Path(data_dir) if data_dir is not None else project_root / "data" / "columbia"
    results_dir = project_root / "analysis_results"
    overlays_dir = Path(maps_dir) if maps_dir is not None else results_dir / "maps" / "geometry"
    features_path = Path(features_dir) if features_dir is not None else results_dir / "features"
    features_path.mkdir(parents=True, exist_ok=True)

    pastas = [
        ("4cam_auth", columbia_dir / "4cam_auth"),
        ("4cam_splc", columbia_dir / "4cam_splc"),
    ]

    arquivos_por_pasta = []
    total_imagens = 0
    for label, pasta in pastas:
        if not pasta.is_dir():
            print(f"[Geometria] Aviso: pasta não encontrada -> {pasta}", flush=True)
            continue
        arquivos = sorted(
            arquivo
            for arquivo in pasta.rglob("*")
            if arquivo.is_file() and arquivo.suffix.lower() in EXTENSOES_IMAGEM
        )
        arquivos_por_pasta.append((label, arquivos))
        total_imagens += len(arquivos)

    todos_segmentos = []
    resumos_vp = []
    processadas = 0
    imagens_ignoradas: dict[str, int] = {}
    inicio_lote = time.perf_counter()

    def reportar_progresso() -> None:
        nonlocal inicio_lote
        if processadas % 50 != 0:
            return
        tempo_lote = time.perf_counter() - inicio_lote
        print(
            f"[Geometria] Progresso: {processadas}/{total_imagens} imagens; "
            f"últimas 50: {tempo_lote:.2f}s total, "
            f"{tempo_lote / 50:.2f}s/imagem em média.",
            flush=True,
        )
        inicio_lote = time.perf_counter()

    for label, arquivos in arquivos_por_pasta:
        for img_path in arquivos:
            processadas += 1

            out_img = (
                overlays_dir / label / f"{img_path.stem}_geom.png"
                if salvar_mapas
                else None
            )
            segs, vp, motivo_skip = analisar_geometria_imagem(
                img_path,
                label=label,
                out_overlay=out_img,
            )

            if motivo_skip is not None:
                imagens_ignoradas[motivo_skip] = imagens_ignoradas.get(motivo_skip, 0) + 1
                reportar_progresso()
                continue

            todos_segmentos.extend(segs)
            if vp:
                resumos_vp.append(vp)

            reportar_progresso()

    df_segs = pd.DataFrame(todos_segmentos, columns=COLUNAS_SEGMENTOS)
    df_vps = pd.DataFrame(resumos_vp, columns=COLUNAS_PONTOS_FUGA)

    segs_csv = features_path / "segmentos_linhas.csv"
    vps_csv = features_path / "pontos_fuga.csv"

    df_segs.to_csv(segs_csv, index=False)
    df_vps.to_csv(vps_csv, index=False)

    tempo_total = time.perf_counter() - tempo_inicio_total
    detalhes_ignoradas = ", ".join(
        f"{motivo}: {quantidade}" for motivo, quantidade in imagens_ignoradas.items()
    ) or "nenhuma"
    print(
        f"\n[Geometria] Concluído: {processadas}/{total_imagens} imagens "
        f"processadas em {tempo_total:.2f}s; ignoradas: {detalhes_ignoradas}."
    )
    print(f"[Geometria] Segmentos salvos em: {segs_csv} ({len(df_segs)} linhas)")
    print(f"[Geometria] Pontos de fuga salvos em: {vps_csv}")
    return df_segs, df_vps, segs_csv, vps_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa a análise geométrica.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Diretório base do dataset.")
    parser.add_argument("--maps-dir", type=Path, default=None, help="Diretório de saída dos mapas.")
    parser.add_argument("--features-dir", type=Path, default=None, help="Diretório de saída dos CSVs.")
    parser.add_argument(
        "--no-maps",
        action="store_true",
        help="Não gera nem sobrescreve os mapas.",
    )
    args = parser.parse_args()
    rodar_analise_geometria(
        data_dir=args.data_dir,
        maps_dir=args.maps_dir,
        features_dir=args.features_dir,
        salvar_mapas=not args.no_maps,
    )