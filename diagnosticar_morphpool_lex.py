"""
Diagnóstico previo al entrenamiento: compara las imágenes reducidas en la primera
etapa de submuestreo entre MorphPool actual (orden reducido R) y MorphPool
lexicográfico completo (orden total R_hat del artículo de Vázquez Noguera et al., 2019).

Mide sobre el dataset indicado (default: archive2, entrada 224x224 de ResNet-18):
  - % de bloques 2x2 con empate en el máximo de T(v) entre colores RGB distintos.
  - % de bloques 2x2 donde cambia el píxel RGB elegido respecto a MorphPool actual.

Exporta automáticamente un informe en PDF (y opcionalmente JSON/HTML) además de mostrar
las tablas en consola.
"""

import argparse
from datetime import datetime
import html as html_lib
import json
import os
import shutil
import subprocess
import tempfile
import time
import torch

from morph_pool_layer import AdaptiveMorphPooling2d, format_domain_label, normalize_partition
from train_eval import FastRAMDataset, transform_pretrained, transform_simple, get_best_device


def run_unit_tests():
    """Verifica con casos sintéticos exactos el desempate lexicográfico R > G > B (Def. 3)."""
    layer_old = AdaptiveMorphPooling2d(2, 2, metric="SMO", stat_window=2, partition="W1", lexicographical=False)
    layer_lex = AdaptiveMorphPooling2d(2, 2, metric="SMO", stat_window=2, partition="W1", lexicographical=True)

    # Caso 1: desempate por canal R (R > G > B según v_hat = (T(v), R, G, B))
    x_win_test = torch.zeros((1, 3, 1, 1, 4), dtype=torch.float32)
    x_win_test[0, :, 0, 0, 0] = torch.tensor([0.2, 0.8, 0.2])  # T = 0.38
    x_win_test[0, :, 0, 0, 1] = torch.tensor([0.3, 0.6, 0.2])  # T = 0.38 (R mayor: 0.3 > 0.2)
    x_win_test[0, :, 0, 0, 2] = torch.tensor([0.1, 0.1, 0.1])
    x_win_test[0, :, 0, 0, 3] = torch.tensor([0.1, 0.1, 0.1])
    psi_test = torch.tensor([[[[[0.6]]], [[[0.3]]], [[[0.1]]]]], dtype=torch.float32)
    score_test = torch.sum(x_win_test * psi_test, dim=1)
    assert abs(float(score_test[0, 0, 0, 0]) - float(score_test[0, 0, 0, 1])) < 1e-7

    idx_old = torch.argmax(score_test, dim=-1, keepdim=True)
    idx_lex = layer_lex._select_lexicographical(x_win_test, score_test)
    assert idx_old.item() == 0, f"Esperado idx_old=0, obtenido {idx_old.item()}"
    assert idx_lex.item() == 1, f"Esperado idx_lex=1 (por R=0.3 > R=0.2), obtenido {idx_lex.item()}"

    # Caso 2: desempate hasta el 3er canal (B)
    x_win_b = x_win_test.clone()
    x_win_b[0, :, 0, 0, 0] = torch.tensor([0.5, 0.5, 0.2])
    x_win_b[0, :, 0, 0, 1] = torch.tensor([0.5, 0.5, 0.9])
    psi_b = torch.tensor([[[[[0.5]]], [[[0.5]]], [[[0.0]]]]], dtype=torch.float32)
    score_b = torch.sum(x_win_b * psi_b, dim=1)
    idx_lex_b = layer_lex._select_lexicographical(x_win_b, score_b)
    assert idx_lex_b.item() == 1, f"Esperado idx_lex_b=1 (3er canal B=0.9 > 0.2), obtenido {idx_lex_b.item()}"

    # Caso 3: empate entre dos píxeles IDÉNTICOS (no debe contar como colores distintos ni cambiar)
    x_same = torch.tensor([[
        [[0.8, 0.8], [0.1, 0.1]],
        [[0.4, 0.4], [0.2, 0.2]],
        [[0.3, 0.3], [0.1, 0.1]],
    ]], dtype=torch.float32)
    res_same = layer_lex.compare_lexicographical(x_same)
    assert res_same["tied_any_count"] == 1
    assert res_same["tied_distinct_rgb_count"] == 0
    assert res_same["changed_pixel_count"] == 0

    # Caso 4: forward(lexicographical=True/False) coincide bit a bit con compare_lexicographical
    torch.manual_seed(0)
    x_rand = torch.randn(4, 3, 16, 16)
    res_rand = layer_lex.compare_lexicographical(x_rand)
    assert torch.equal(layer_old(x_rand), res_rand["orig_out"])
    assert torch.equal(layer_lex(x_rand), res_rand["lex_out"])
    print("[OK] Pruebas unitarias de desempate lexicográfico superadas.", flush=True)


@torch.inference_mode()
def evaluate_split_fast(tensor_imgs, metric, partition, stat_window, device, batch_size=64, atols=(0.0, 1e-6)):
    """Una sola pasada sobre tensor_imgs calculando estadísticos exactos para cada tolerancia."""
    p_norm = normalize_partition(partition, stat_window)
    layer = AdaptiveMorphPooling2d(
        2, 2, metric=metric, stat_window=stat_window, partition=p_norm, lexicographical=True
    ).to(device).eval()

    acc = {
        atol: {
            "domain": format_domain_label(p_norm, stat_window),
            "total_imgs": int(tensor_imgs.size(0)),
            "total_blocks": 0,
            "tied_any": 0,
            "tied_distinct": 0,
            "changed_pixel": 0,
            "imgs_with_tie_distinct": 0,
            "imgs_with_change": 0,
        }
        for atol in atols
    }

    n = tensor_imgs.size(0)
    for i in range(0, n, batch_size):
        batch = tensor_imgs[i:i + batch_size].to(device, non_blocking=True)
        B, C, _, _ = batch.shape
        x_win, psi, score = layer._extract_windows_psi_score(batch)
        _, _, H_out, W_out, _ = x_win.shape

        orig_idx = torch.argmax(score, dim=-1, keepdim=True)
        orig_out = torch.gather(
            x_win, dim=-1, index=orig_idx.unsqueeze(1).expand(B, C, H_out, W_out, 1)
        ).squeeze(-1)
        s_max = score.amax(dim=-1, keepdim=True)

        for atol in atols:
            tmask = (score >= (s_max - atol)) if atol > 0.0 else (score == s_max)
            tied_any_b = tmask.sum(dim=-1) > 1

            fidx = torch.argmax(tmask.to(torch.int8), dim=-1, keepdim=True)
            ref = torch.gather(
                x_win, dim=-1, index=fidx.unsqueeze(1).expand(B, C, H_out, W_out, 1)
            )
            tied_dist_b = (tmask & (x_win != ref).any(dim=1)).any(dim=-1)

            lex_idx = layer._select_lexicographical(x_win, score, atol=atol)
            lex_out = torch.gather(
                x_win, dim=-1, index=lex_idx.unsqueeze(1).expand(B, C, H_out, W_out, 1)
            ).squeeze(-1)
            changed_b = (lex_out != orig_out).any(dim=1)

            st = acc[atol]
            st["total_blocks"] += int(B * H_out * W_out)
            st["tied_any"] += int(tied_any_b.sum().item())
            st["tied_distinct"] += int(tied_dist_b.sum().item())
            st["changed_pixel"] += int(changed_b.sum().item())
            st["imgs_with_tie_distinct"] += int(tied_dist_b.any(dim=(1, 2)).sum().item())
            st["imgs_with_change"] += int(changed_b.any(dim=(1, 2)).sum().item())

    return acc


def _sum_stats(s1, s2):
    return {
        "domain": s1["domain"],
        "total_imgs": s1["total_imgs"] + s2["total_imgs"],
        "total_blocks": s1["total_blocks"] + s2["total_blocks"],
        "tied_any": s1["tied_any"] + s2["tied_any"],
        "tied_distinct": s1["tied_distinct"] + s2["tied_distinct"],
        "changed_pixel": s1["changed_pixel"] + s2["changed_pixel"],
        "imgs_with_tie_distinct": s1["imgs_with_tie_distinct"] + s2["imgs_with_tie_distinct"],
        "imgs_with_change": s1["imgs_with_change"] + s2["imgs_with_change"],
    }


def _print_row(r, elapsed):
    tb = r["total_blocks"]
    p_any = 100.0 * r["tied_any"] / tb
    p_dist = 100.0 * r["tied_distinct"] / tb
    p_chg = 100.0 * r["changed_pixel"] / tb
    print(
        f"{r['domain']:<28} | {tb:>13,} | "
        f"{r['tied_any']:>9,} ({p_any:6.3f}%) | "
        f"{r['tied_distinct']:>9,} ({p_dist:7.4f}%) | "
        f"{r['changed_pixel']:>9,} ({p_chg:7.4f}%) | "
        f"{r['imgs_with_change']:>5}/{r['total_imgs']:<5} ({elapsed:.1f}s)",
        flush=True,
    )


def _fmt_table_rows_html(rows, dt_map):
    out = []
    for r in rows:
        tb = r["total_blocks"]
        p_any = 100.0 * r["tied_any"] / tb if tb else 0.0
        p_dist = 100.0 * r["tied_distinct"] / tb if tb else 0.0
        p_chg = 100.0 * r["changed_pixel"] / tb if tb else 0.0
        p_imgs = 100.0 * r["imgs_with_change"] / r["total_imgs"] if r["total_imgs"] else 0.0
        dom = html_lib.escape(r["domain"])
        dt = dt_map.get(r["domain"], 0.0)
        out.append(
            f"<tr>"
            f"<td class='dom'>{dom}</td>"
            f"<td class='num grp-end'>{tb:,}</td>"
            f"<td class='num'>{r['tied_any']:,} <span class='pct'>({p_any:.3f}%)</span></td>"
            f"<td class='num grp-end'>{r['tied_distinct']:,} <span class='pct'>({p_dist:.4f}%)</span></td>"
            f"<td class='num strong'>{r['changed_pixel']:,} <span class='pct'>({p_chg:.4f}%)</span></td>"
            f"<td class='num grp-end'>{r['imgs_with_change']:,}/{r['total_imgs']:,} <span class='pct'>({p_imgs:.2f}%)</span></td>"
            f"<td class='num muted'>{dt:.1f}s</td>"
            f"</tr>"
        )
    return "\n".join(out)


def _render_table_section_html(heading, rows, dt_map, tag="h2"):
    return f"""
    <section class="sec">
        <{tag}>{heading}</{tag}>
        <table>
            <thead>
                <tr class="hdr-group">
                    <th rowspan="2">Dominio</th>
                    <th rowspan="2" class="center grp-end">Bloques 2&times;2</th>
                    <th colspan="2" class="center grp-end">Empates en m&aacute;x. T(v)</th>
                    <th colspan="2" class="center grp-end">Cambio vs. MorphPool actual</th>
                    <th rowspan="2" class="center">Tiempo</th>
                </tr>
                <tr class="hdr-sub">
                    <th class="num">Total</th>
                    <th class="num grp-end">Colores distintos</th>
                    <th class="num">Cambia p&iacute;xel</th>
                    <th class="num grp-end">Imgs afectadas</th>
                </tr>
            </thead>
            <tbody>
                {_fmt_table_rows_html(rows, dt_map)}
            </tbody>
        </table>
    </section>
    """


def build_diagnostic_html(payload):
    """Construye un informe HTML autocontenido (sin dependencias externas) listo para exportar a PDF."""
    meta = payload["meta"]
    dt_map = {item["domain"]: item["elapsed_s"] for item in payload["configs"]}

    exact_all = [item["all"]["0.0"] for item in payload["configs"]]
    exact_train = [item["train"]["0.0"] for item in payload["configs"]]
    exact_test = [item["test"]["0.0"] for item in payload["configs"]]
    tol_all = [item["all"].get("1e-06") for item in payload["configs"] if "1e-06" in item["all"]]

    max_row = max(exact_all, key=lambda r: r["changed_pixel"], default=None)
    max_chg_exact = max_row["changed_pixel"] if max_row else 0
    max_chg_imgs = max_row["imgs_with_change"] if max_row else 0
    max_dom = html_lib.escape(max_row["domain"]) if max_row else "-"
    total_blocks = exact_all[0]["total_blocks"] if exact_all else 0
    total_imgs = meta["total_images"]
    max_chg_pct = (100.0 * max_chg_exact / total_blocks) if total_blocks else 0.0

    tol_section = ""
    if tol_all:
        tol_section = _render_table_section_html(
            "3. Tolerancia num&eacute;rica FP32 (<code>atol = 1e-6</code>, train + test)",
            tol_all,
            dt_map,
        )

    res_shape = "224&times;224" if meta["model"] != "simple" else "112&times;112"
    blocks_per_img = (total_blocks // total_imgs) if total_imgs else 0
    if max_chg_exact == 0:
        resumen_txt = "Con <code>atol = 0.0</code>, las salidas reducidas son id&eacute;nticas en todas las configuraciones."
    else:
        resumen_txt = (
            f"Con <code>atol = 0.0</code>, el cambio m&aacute;ximo se da en <strong>{max_dom}</strong>: "
            f"{max_chg_exact:,} de {total_blocks:,} bloques ({max_chg_pct:.4f}%), en {max_chg_imgs:,}/{total_imgs:,} im&aacute;genes."
        )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Diagn&oacute;stico MorphPool Lexicogr&aacute;fico &mdash; {html_lib.escape(meta['dataset'])}</title>
<style>
    @page {{
        size: A4 portrait;
        margin: 10mm 13mm;
    }}
    * {{
        box-sizing: border-box;
        -webkit-print-color-adjust: exact !important;
        print-color-adjust: exact !important;
    }}
    body {{
        font-family: "Segoe UI", Arial, Helvetica, sans-serif;
        color: #111827;
        background: #ffffff;
        margin: 0;
        font-size: 8.6pt;
        line-height: 1.35;
    }}
    .header {{
        border-bottom: 1.5px solid #111827;
        padding-bottom: 6px;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        gap: 12px;
    }}
    h1 {{
        font-size: 12.5pt;
        font-weight: 700;
        margin: 0 0 2px 0;
        color: #111827;
    }}
    .subtitle {{
        font-size: 8.2pt;
        color: #4b5563;
        margin: 0;
    }}
    .meta-right {{
        font-size: 7.5pt;
        color: #4b5563;
        font-family: Consolas, "Courier New", monospace;
        text-align: right;
        white-space: nowrap;
    }}
    .params {{
        display: flex;
        flex-wrap: wrap;
        gap: 4px 18px;
        padding: 4px 0 6px 0;
        margin-bottom: 8px;
        border-bottom: 1px solid #d1d5db;
        font-size: 8pt;
        color: #374151;
    }}
    .params span strong {{
        color: #111827;
        font-weight: 600;
    }}
    .sec {{
        margin-bottom: 9px;
        break-inside: avoid;
        page-break-inside: avoid;
    }}
    h2 {{
        font-size: 9.2pt;
        font-weight: 700;
        margin: 0 0 3px 0;
        color: #111827;
    }}
    h3 {{
        font-size: 8.3pt;
        font-weight: 600;
        margin: 5px 0 2px 0;
        color: #374151;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 7.5pt;
        border: 1.2px solid #111827;
    }}
    th {{
        background: #f3f4f6;
        color: #111827;
        font-weight: 600;
        text-align: left;
        padding: 3px 5px;
        border-right: 1px solid #9ca3af;
        border-bottom: 1px solid #9ca3af;
        font-size: 7.1pt;
        white-space: nowrap;
        vertical-align: middle;
    }}
    tr.hdr-group th {{
        background: #e5e7eb;
    }}
    tr.hdr-sub th {{
        background: #f3f4f6;
        border-bottom: 1.2px solid #111827;
    }}
    th[rowspan="2"] {{
        border-bottom: 1.2px solid #111827;
    }}
    th.center, tr.hdr-sub th.num {{
        text-align: center;
    }}
    td {{
        padding: 2.8px 5px;
        border-right: 1px solid #cbd5e1;
        border-bottom: 1px solid #e5e7eb;
    }}
    th:last-child, td:last-child {{
        border-right: none;
    }}
    th.grp-end, td.grp-end {{
        border-right: 1.2px solid #6b7280;
    }}
    tr:last-child td {{
        border-bottom: none;
    }}
    .dom {{
        font-weight: 600;
        color: #111827;
        white-space: nowrap;
    }}
    .num {{
        text-align: right;
        font-family: Consolas, "Courier New", monospace;
        white-space: nowrap;
    }}
    .strong {{
        font-weight: 600;
    }}
    .pct {{
        color: #6b7280;
        font-weight: 400;
        font-size: 7.3pt;
    }}
    .muted {{
        color: #6b7280;
    }}
    code {{
        font-family: Consolas, "Courier New", monospace;
        font-size: 7.8pt;
    }}
    .footnote {{
        margin-top: 8px;
        padding-top: 6px;
        border-top: 1px solid #d1d5db;
        font-size: 7.8pt;
        color: #374151;
    }}
    .footnote p {{
        margin: 0 0 3px 0;
    }}
</style>
</head>
<body>
    <div class="header">
        <div>
            <h1>Comparaci&oacute;n MorphPool actual vs. orden lexicogr&aacute;fico adaptativo</h1>
            <p class="subtitle">Primera capa de submuestreo &middot; {html_lib.escape(meta['dataset'])} &middot; {html_lib.escape(meta['model'])} ({res_shape}, FP32) &middot; descriptor {html_lib.escape(meta['metric'])}</p>
        </div>
        <div class="meta-right">
            {html_lib.escape(meta['device'])}
        </div>
    </div>

    <div class="params">
        <span><strong>Im&aacute;genes:</strong> {meta['train_images']:,} train + {meta['test_images']:,} test ({total_imgs:,} total)</span>
        <span><strong>Bloques 2&times;2:</strong> {total_blocks:,} ({blocks_per_img:,}/img)</span>
        <span><strong>Criterio:</strong> max <code>T(v) = &lt;v, &psi;&gt;</code>; desempate fijo <code>R &gt; G &gt; B</code></span>
    </div>

    {_render_table_section_html(f"1. Consolidado completo (<code>atol = 0.0</code>, N = {total_imgs:,})", exact_all, dt_map)}

    <section class="sec">
        <h2>2. Desglose por partici&oacute;n (<code>atol = 0.0</code>)</h2>
        {_render_table_section_html(f"2a. train ({meta['train_images']:,} im&aacute;genes)", exact_train, dt_map, tag="h3")}
        {_render_table_section_html(f"2b. test ({meta['test_images']:,} im&aacute;genes)", exact_test, dt_map, tag="h3")}
    </section>

    {tol_section}

    <div class="footnote">
        <p>{resumen_txt}</p>
        <p class="muted"><strong>Notas:</strong> <em>Total</em> incluye bloques planos de color RGB id&eacute;ntico; <em>Colores distintos</em> restringe el conteo a empates en <code>max T(v)</code> entre colores RGB diferentes.</p>
    </div>
</body>
</html>
"""


def _find_headless_browser():
    candidates = [
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        shutil.which("msedge"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def export_diagnostic_reports(payload, pdf_path, html_path=None):
    """Genera el HTML autocontenido y lo exporta a PDF usando navegador headless (o PyMuPDF como respaldo)."""
    html_content = build_diagnostic_html(payload)
    pdf_dir = os.path.dirname(os.path.abspath(pdf_path))
    if pdf_dir:
        os.makedirs(pdf_dir, exist_ok=True)

    tmp_html = None
    if html_path:
        html_dir = os.path.dirname(os.path.abspath(html_path))
        if html_dir:
            os.makedirs(html_dir, exist_ok=True)
        with open(html_path, "w", encoding="utf-8") as fh:
            fh.write(html_content)
        src_html = os.path.abspath(html_path)
    else:
        fd, tmp_html = tempfile.mkstemp(suffix=".html", prefix="diag_morph_lex_")
        os.close(fd)
        with open(tmp_html, "w", encoding="utf-8") as fh:
            fh.write(html_content)
        src_html = tmp_html

    abs_pdf = os.path.abspath(pdf_path)
    browser = _find_headless_browser()
    prof_dir = tempfile.mkdtemp(prefix="diag_chrome_prof_")
    try:
        if browser:
            url = "file:///" + src_html.replace("\\", "/").replace(" ", "%20")
            cmd = [
                browser,
                "--headless=new",
                "--disable-gpu",
                f"--user-data-dir={prof_dir}",
                "--no-pdf-header-footer",
                "--virtual-time-budget=5000",
                f"--print-to-pdf={abs_pdf}",
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode == 0 and os.path.exists(abs_pdf) and os.path.getsize(abs_pdf) > 0:
                return abs_pdf, html_path

        try:
            import fitz  # PyMuPDF fallback si no hay navegador
            story = fitz.Story(html=html_content)
            writer = fitz.DocumentWriter(abs_pdf)
            mediabox = fitz.paper_rect("a4")
            where = mediabox + (36, 32, -36, -32)
            more = True
            while more:
                dev = writer.begin_page(mediabox)
                more, _ = story.place(where)
                story.draw(dev, None)
                writer.end_page()
            writer.close()
            return abs_pdf, html_path
        except Exception as exc:
            raise RuntimeError(
                f"No se pudo exportar el PDF (navegador={browser}). Detalle: {exc}"
            ) from exc
    finally:
        shutil.rmtree(prof_dir, ignore_errors=True)
        if tmp_html and os.path.exists(tmp_html):
            os.remove(tmp_html)


def print_console_report(payload):
    meta = payload["meta"]
    print("\n" + "=" * 124, flush=True)
    print(f" DIAGNÓSTICO PRE-ENTRENAMIENTO | Dataset: {meta['dataset']} | Entrada: {meta['model']} | Descriptor: {meta['metric']}", flush=True)
    print(f" Dispositivo: {meta['device']} | Imágenes: {meta['train_images']} train + {meta['test_images']} test = {meta['total_images']}", flush=True)
    print("=" * 124, flush=True)

    hdr = f"{'Dominio':<28} | {'Bloques 2x2':>13} | {'Empate Total':>19} | {'Empate Col. Dist.':>20} | {'Cambia Píxel':>20} | {'Imgs Cambian':>12}"
    for atol_key in ("0.0", "1e-06"):
        if not all(atol_key in item["all"] for item in payload["configs"]):
            continue
        tol_label = "EXACTO (atol=0.0)" if atol_key == "0.0" else "TOLERANCIA NUMÉRICA (atol=1e-06)"
        print(f"\n=== {tol_label} ===", flush=True)
        for split_key, split_label in (("all", "ALL (train+test)"), ("train", "train"), ("test", "test")):
            if atol_key != "0.0" and split_key != "all":
                continue
            print(f"\n[{split_label}]", flush=True)
            print(hdr, flush=True)
            print("-" * 124, flush=True)
            for item in payload["configs"]:
                _print_row(item[split_key][atol_key], item["elapsed_s"])


def main():
    parser = argparse.ArgumentParser(description="Diagnóstico pre-entrenamiento: MorphPool actual vs. Lexicográfico completo")
    parser.add_argument("-d", "--data-dir", default="archive2", help="Carpeta del dataset (default: archive2)")
    parser.add_argument("--metric", default="SMO", choices=["SMO", "VAR", "ENT", "MEAN", "MIN", "MAX", "MO1", "MO2"])
    parser.add_argument("--model", default="resnet18", choices=["resnet18", "vgg16", "simple"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--skip-unit-tests", action="store_true")
    parser.add_argument("--pdf-output", default=None, help="Ruta del informe PDF de salida (default: reportes/diagnostico_morphpool_lex_<dataset>_<metric>_<model>.pdf)")
    parser.add_argument("--html-output", default=None, help="Opcional: guarda también la versión HTML del diagnóstico")
    parser.add_argument("--json-output", default=None, help="Opcional: guarda los conteos crudos en JSON")
    parser.add_argument("--from-json", default=None, help="Opcional: genera consola y PDF a partir de un JSON previo sin recalcular")
    parser.add_argument("--no-pdf", action="store_true", help="Desactiva la exportación automática a PDF")
    args = parser.parse_args()

    if not args.skip_unit_tests:
        run_unit_tests()

    if args.from_json:
        with open(args.from_json, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        ds_tag = payload["meta"]["dataset"]
        metric_tag = payload["meta"]["metric"]
        model_tag = payload["meta"]["model"]
    else:
        device, device_name, _ = get_best_device()
        transform = transform_simple if args.model == "simple" else transform_pretrained
        train_ds = FastRAMDataset(os.path.join(args.data_dir, "train"), transform=transform)
        test_ds = FastRAMDataset(os.path.join(args.data_dir, "test"), transform=transform)

        configs = [
            ("W1", 2),
            ("W9", 2),
            ("W49", 2),
            ("W0", 7),
            ("W0", 2),
        ]
        atols = (0.0, 1e-6)
        ds_tag = os.path.basename(os.path.normpath(args.data_dir))
        metric_tag = args.metric
        model_tag = args.model

        config_entries = []
        for part, sw in configs:
            t0 = time.time()
            st_tr = evaluate_split_fast(train_ds.images, args.metric, part, sw, device, batch_size=args.batch_size, atols=atols)
            st_te = evaluate_split_fast(test_ds.images, args.metric, part, sw, device, batch_size=args.batch_size, atols=atols)
            dt = time.time() - t0
            entry = {
                "domain": st_tr[0.0]["domain"],
                "partition": part,
                "stat_window": sw,
                "elapsed_s": dt,
                "train": {str(a): st_tr[a] for a in atols},
                "test": {str(a): st_te[a] for a in atols},
                "all": {str(a): _sum_stats(st_tr[a], st_te[a]) for a in atols},
            }
            config_entries.append(entry)
            print(f"  -> Calculado {entry['domain']} en {dt:.1f}s", flush=True)

        payload = {
            "meta": {
                "dataset": ds_tag,
                "model": args.model,
                "metric": args.metric,
                "device": device_name,
                "train_images": len(train_ds),
                "test_images": len(test_ds),
                "total_images": len(train_ds) + len(test_ds),
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
            "configs": config_entries,
        }

    print_console_report(payload)

    if args.json_output:
        j_dir = os.path.dirname(os.path.abspath(args.json_output))
        if j_dir:
            os.makedirs(j_dir, exist_ok=True)
        with open(args.json_output, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        print(f"\n[OK] JSON guardado en: {args.json_output}", flush=True)

    if not args.no_pdf:
        pdf_path = args.pdf_output or os.path.join(
            "reportes", f"diagnostico_morphpool_lex_{ds_tag}_{metric_tag}_{model_tag}.pdf"
        )
        out_pdf, out_html = export_diagnostic_reports(payload, pdf_path=pdf_path, html_path=args.html_output)
        print(f"[OK] Informe PDF exportado en: {out_pdf}", flush=True)
        if out_html:
            print(f"[OK] Informe HTML guardado en: {out_html}", flush=True)


if __name__ == "__main__":
    main()
