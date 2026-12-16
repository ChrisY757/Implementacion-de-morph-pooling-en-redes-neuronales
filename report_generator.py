import os
import time


def _svg_loss_curves(losses_a, losses_b, epochs):
    """Gráfico SVG compacto de la pérdida BCE por época."""
    width, height = 460, 220
    pad_l, pad_r, pad_t, pad_b = 44, 16, 16, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_losses = losses_a + losses_b
    min_val = max(0.0, min(all_losses) * 0.9)
    max_val = max(all_losses) * 1.05
    val_range = max_val - min_val if max_val > min_val else 1.0

    def pt(epoch_idx, val):
        x = pad_l + (epoch_idx / max(1, epochs - 1)) * plot_w
        y = pad_t + (1.0 - (val - min_val) / val_range) * plot_h
        return x, y

    grid = []
    for i in range(5):
        y_val = min_val + (val_range * i / 4)
        y_pos = pad_t + (1.0 - i / 4) * plot_h
        grid.append(f'<line x1="{pad_l}" y1="{y_pos:.1f}" x2="{width - pad_r}" y2="{y_pos:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        grid.append(f'<text x="{pad_l - 6}" y="{y_pos + 3:.1f}" text-anchor="end" font-size="10" fill="#64748b">{y_val:.3f}</text>')

    step_x = max(1, (epochs - 1) // 5) if epochs > 6 else 1
    tick_indices = list(range(0, epochs, step_x))
    if (epochs - 1) not in tick_indices:
        tick_indices.append(epochs - 1)

    x_labels = []
    for e in tick_indices:
        x_pos = pad_l + (e / max(1, epochs - 1)) * plot_w
        x_labels.append(f'<text x="{x_pos:.1f}" y="{height - 10}" text-anchor="middle" font-size="10" fill="#64748b">{e + 1}</text>')

    def make_path(losses, color):
        pts = [pt(i, l) for i, l in enumerate(losses)]
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>' for x, y in pts) if epochs <= 15 else ""
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>{dots}'

    return (
        f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        f'{"".join(grid)}{"".join(x_labels)}'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        f'{make_path(losses_a, "#ef4444")}{make_path(losses_b, "#10b981")}'
        f'</svg>'
    )


def _svg_roc_curves(fpr_a, tpr_a, fpr_b, tpr_b):
    """Gráfico SVG compacto de la curva ROC comparativa."""
    width, height = 360, 240
    pad_l, pad_r, pad_t, pad_b = 40, 16, 16, 32
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def pt(fpr, tpr):
        return pad_l + fpr * plot_w, pad_t + (1.0 - tpr) * plot_h

    def downsample_path(fpr_list, tpr_list, color):
        step = max(1, len(fpr_list) // 45)
        coords = [pt(fpr_list[i], tpr_list[i]) for i in range(0, len(fpr_list), step)]
        end_pt = pt(fpr_list[-1], tpr_list[-1])
        if coords[-1] != end_pt:
            coords.append(end_pt)
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in coords)
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>'

    ticks = []
    for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        xp = pad_l + v * plot_w
        yp = pad_t + (1.0 - v) * plot_h
        ticks.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#f1f5f9"/>')
        ticks.append(f'<text x="{pad_l - 6}" y="{yp + 3:.1f}" text-anchor="end" font-size="9" fill="#64748b">{v:.1f}</text>')
        ticks.append(f'<text x="{xp:.1f}" y="{height - 10}" text-anchor="middle" font-size="9" fill="#64748b">{v:.1f}</text>')

    diag = f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t}" stroke="#cbd5e1" stroke-dasharray="4,4"/>'
    return (
        f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        f'{"".join(ticks)}{diag}'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#94a3b8"/>'
        f'{downsample_path(fpr_a, tpr_a, "#ef4444")}{downsample_path(fpr_b, tpr_b, "#10b981")}'
        f'</svg>'
    )


def generate_html_report(baseline, proposed, config, output_path="reporte_experimento_melanoma.html"):
    """Genera un informe HTML compacto, legible para humanos y liviano en tokens."""
    d_acc = proposed["acc"] - baseline["acc"]
    d_sens = proposed["sens"] - baseline["sens"]
    d_spec = proposed["spec"] - baseline["spec"]
    d_auc = proposed["auc"] - baseline["auc"]
    time_diff = proposed["elapsed"] - baseline["elapsed"]

    loss_svg = _svg_loss_curves(baseline["epoch_losses"], proposed["epoch_losses"], len(baseline["epoch_losses"]))
    roc_svg = _svg_roc_curves(baseline["fpr"], baseline["tpr"], proposed["fpr"], proposed["tpr"])

    def badge(diff, is_pct=True):
        val = diff * 100 if is_pct else diff
        sym = "+" if val > 0 else ""
        unit = "%" if is_pct else ""
        fmt = f"{val:.2f}" if is_pct else f"{val:.4f}"
        cls = "pos" if val >= 0 else "neg"
        return f'<span class="badge {cls}">{sym}{fmt}{unit}</span>'

    pool_code = str(config.get("pool", "max")).lower()
    prop_short = "Morph-Lex" if config.get("morph_lex") else "Morph"
    if pool_code == "soft":
        pool_tag = f"SoftPool (ICCV 2021) vs {prop_short}"
    elif pool_code == "maxblur":
        b_sz = config.get("blur_size", 3)
        b_name = {2: "Rect-2", 3: "Tri-3", 5: "Bin-5"}.get(b_sz, f"m={b_sz}")
        pool_tag = f"MaxBlurPool (ICML 2019, {b_name}) vs {prop_short}"
    elif pool_code in ("mixed", "gated", "tree2", "tree3"):
        mgt_names = {
            "mixed": "MixedPool (AISTATS 2016)",
            "gated": "GatedPool (AISTATS 2016)",
            "tree2": "TreePool 2-Level (AISTATS 2016)",
            "tree3": "TreePool 3-Level (AISTATS 2016)",
        }
        pool_tag = f"{mgt_names[pool_code]} vs {prop_short}"
    elif pool_code in ("dpp_sym", "dpp_asym", "dpp"):
        dpp_names = {
            "dpp": "Lite-DPP Sym (CVPR 2018)",
            "dpp_sym": "Lite-DPP Sym (CVPR 2018)",
            "dpp_asym": "Lite-DPP Asym (CVPR 2018)",
        }
        pool_tag = f"{dpp_names[pool_code]} vs {prop_short}"
    elif pool_code == "stochastic":
        pool_tag = f"StochasticPool (ICLR 2013) vs {prop_short}"
    elif pool_code == "morph":
        pool_tag = f"MorphPool Actual vs {prop_short}"
    else:
        pool_tag = f"{pool_code.upper()} vs {prop_short}"
    scope_code = str(config.get("pool_scope", "first")).lower()
    if scope_code != "first":
        pool_tag = f"{pool_tag} [{scope_code}]"
    model_tag = str(config.get("model", "simple")).upper()
    domain_lbl = config.get("domain_label", f"B{config.get('stat_window', 2)}{config.get('partition', 'W0')}")
    fn_diff = proposed["fn"] - baseline["fn"]
    fn_note = f"{fn_diff:+d} FN" if fn_diff != 0 else "0 FN"

    html_content = f'''<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>{model_tag} ({pool_tag}) | Seed {config.get('seed', 42)}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#f8fafc;color:#0f172a;max-width:1040px;margin:0 auto;padding:18px;font-size:13px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:14px;margin-bottom:14px}}
.hdr{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}}
h1{{font-size:18px;margin:0}}
h2{{font-size:14px;margin:0 0 10px}}
.meta{{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;font-size:12px;color:#475569}}
.meta span{{background:#f1f5f9;padding:4px 8px;border-radius:6px}}
.grid4{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin-bottom:14px}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px;margin-bottom:14px}}
.kpi-lbl{{font-size:11px;text-transform:uppercase;color:#64748b;font-weight:700}}
.kpi-val{{font-size:22px;font-weight:800;font-family:ui-monospace,monospace;margin:4px 0}}
.kpi-sub{{display:flex;justify-content:space-between;font-size:12px;color:#64748b}}
.badge{{padding:2px 6px;border-radius:4px;font-size:11px;font-weight:700;font-family:ui-monospace,monospace}}
.pos{{background:#d1fae5;color:#065f46}}
.neg{{background:#ffe4e6;color:#9f1239}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th,td{{padding:7px 8px;border-bottom:1px solid #f1f5f9;text-align:left}}
th{{background:#f8fafc;color:#475569;font-size:11px;text-transform:uppercase}}
.mono{{font-family:ui-monospace,monospace}}
.cm-grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px;text-align:center}}
.cm-box{{padding:8px;border-radius:6px;border:1px solid #e2e8f0}}
.cm-ok{{background:#ecfdf5;border-color:#a7f3d0}}
.cm-fp{{background:#fffbeb;border-color:#fde68a}}
.cm-fn{{background:#fff1f2;border-color:#fecdd3}}
.cm-n{{font-size:18px;font-weight:800;font-family:ui-monospace,monospace}}
.leg{{font-size:11px;color:#64748b;display:flex;gap:12px;margin-bottom:6px}}
.btn{{background:#0f172a;color:#fff;border:none;padding:6px 12px;border-radius:6px;cursor:pointer;font-size:11px;font-weight:600}}
@media print{{.no-print{{display:none}}body{{background:#fff}}}}
</style>
</head>
<body>
<div class="card">
  <div class="hdr">
    <div>
      <h1>{model_tag} — {pool_tag}</h1>
      <div class="meta">
        <span><b>Dataset:</b> {config.get('dataset', 'ISIC')}</span>
        <span><b>Descriptor:</b> {config.get('metric', 'SMO')}</span>
        <span><b>Dominio:</b> {domain_lbl}</span>
        <span><b>Train/Test:</b> {config.get('train_samples', 'N/A')}/{config.get('test_samples', 'N/A')}</span>
        <span><b>Épocas:</b> {config.get('epochs', 5)}</span>
        <span><b>Batch:</b> {config.get('batch_size', 64)}</span>
        <span><b>Seed:</b> {config.get('seed', 42)}</span>
        <span><b>Res:</b> {config.get('resolution', '112x112')}</span>
        <span><b>Fecha:</b> {config.get('date', time.strftime('%Y-%m-%d %H:%M:%S'))}</span>
      </div>
    </div>
    <button class="btn no-print" onclick="window.print()">PDF</button>
  </div>
</div>

<div class="grid4">
  <div class="card" style="margin:0">
    <div class="kpi-lbl">Accuracy {badge(d_acc)}</div>
    <div class="kpi-val">{proposed['acc']*100:.2f}%</div>
    <div class="kpi-sub"><span>Base: {baseline['acc']*100:.2f}%</span><span>Δ {d_acc*100:+.2f}%</span></div>
  </div>
  <div class="card" style="margin:0;border-color:#818cf8">
    <div class="kpi-lbl">Sensibilidad ★ {badge(d_sens)}</div>
    <div class="kpi-val">{proposed['sens']*100:.2f}%</div>
    <div class="kpi-sub"><span>Base: {baseline['sens']*100:.2f}%</span><span>{fn_note}</span></div>
  </div>
  <div class="card" style="margin:0">
    <div class="kpi-lbl">Especificidad {badge(d_spec)}</div>
    <div class="kpi-val">{proposed['spec']*100:.2f}%</div>
    <div class="kpi-sub"><span>Base: {baseline['spec']*100:.2f}%</span><span>Δ {d_spec*100:+.2f}%</span></div>
  </div>
  <div class="card" style="margin:0">
    <div class="kpi-lbl">AUC-ROC {badge(d_auc, False)}</div>
    <div class="kpi-val">{proposed['auc']:.4f}</div>
    <div class="kpi-sub"><span>Base: {baseline['auc']:.4f}</span><span>Δ {d_auc:+.4f}</span></div>
  </div>
</div>

<div class="card">
  <h2>Comparativa Directa</h2>
  <table>
    <thead>
      <tr><th>Métrica</th><th>{baseline['name']}</th><th>{proposed['name']}</th><th>Δ</th></tr>
    </thead>
    <tbody class="mono">
      <tr><td>Accuracy</td><td>{baseline['acc']*100:.2f}%</td><td><b>{proposed['acc']*100:.2f}%</b></td><td>{badge(d_acc)}</td></tr>
      <tr><td>Sensibilidad</td><td>{baseline['sens']*100:.2f}%</td><td><b>{proposed['sens']*100:.2f}%</b></td><td>{badge(d_sens)}</td></tr>
      <tr><td>Especificidad</td><td>{baseline['spec']*100:.2f}%</td><td><b>{proposed['spec']*100:.2f}%</b></td><td>{badge(d_spec)}</td></tr>
      <tr><td>AUC-ROC</td><td>{baseline['auc']:.4f}</td><td><b>{proposed['auc']:.4f}</b></td><td>{badge(d_auc, False)}</td></tr>
      <tr><td>Loss Final</td><td>{baseline['epoch_losses'][-1]:.4f}</td><td><b>{proposed['epoch_losses'][-1]:.4f}</b></td><td>{proposed['epoch_losses'][-1]-baseline['epoch_losses'][-1]:+.4f}</td></tr>
      <tr><td>Tiempo</td><td>{baseline['elapsed']:.2f}s</td><td><b>{proposed['elapsed']:.2f}s</b></td><td>{time_diff:+.2f}s ({(proposed['elapsed']/max(baseline['elapsed'],1e-6)):.2f}x)</td></tr>
    </tbody>
  </table>
</div>

<div class="grid2">
  <div class="card" style="margin:0">
    <h2>Matriz Baseline — {baseline['name']}</h2>
    <div class="cm-grid">
      <div class="cm-box cm-ok"><div>TN (Sano)</div><div class="cm-n">{baseline['tn']}</div></div>
      <div class="cm-box cm-fp"><div>FP (Falsa alarma)</div><div class="cm-n">{baseline['fp']}</div></div>
      <div class="cm-box cm-fn"><div>FN (Melanoma omitido)</div><div class="cm-n">{baseline['fn']}</div></div>
      <div class="cm-box cm-ok"><div>TP (Melanoma)</div><div class="cm-n">{baseline['tp']}</div></div>
    </div>
  </div>
  <div class="card" style="margin:0;border-color:#818cf8">
    <h2>Matriz Propuesto — {proposed['name']}</h2>
    <div class="cm-grid">
      <div class="cm-box cm-ok"><div>TN (Sano)</div><div class="cm-n">{proposed['tn']}</div></div>
      <div class="cm-box cm-fp"><div>FP (Falsa alarma)</div><div class="cm-n">{proposed['fp']}</div></div>
      <div class="cm-box cm-fn"><div>FN (Melanoma omitido)</div><div class="cm-n">{proposed['fn']}</div></div>
      <div class="cm-box cm-ok"><div>TP (Melanoma)</div><div class="cm-n">{proposed['tp']}</div></div>
    </div>
  </div>
</div>

<div class="grid2">
  <div class="card" style="margin:0">
    <h2>BCE Loss</h2>
    <div class="leg"><span style="color:#ef4444">● Base ({baseline['epoch_losses'][-1]:.4f})</span><span style="color:#10b981">● Prop ({proposed['epoch_losses'][-1]:.4f})</span></div>
    {loss_svg}
  </div>
  <div class="card" style="margin:0">
    <h2>Curva ROC</h2>
    <div class="leg"><span style="color:#ef4444">● Base ({baseline['auc']:.4f})</span><span style="color:#10b981">● Prop ({proposed['auc']:.4f})</span></div>
    {roc_svg}
  </div>
</div>
</body>
</html>'''

    reports_dir = "reportes"
    if not os.path.dirname(output_path):
        output_path = os.path.join(reports_dir, output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return os.path.abspath(output_path)
