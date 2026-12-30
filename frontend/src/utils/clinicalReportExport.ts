// Print-ready Clinical Genomic Report generator (opens clean lab-styled window & invokes Save as PDF)

function escapeHtml(value: unknown): string {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function openPrintWindow(title: string, bodyHtml: string) {
  const win = window.open("", "_blank", "width=980,height=820");
  if (!win) {
    alert("Trình duyệt đang chặn cửa sổ bật lên (pop-up). Vui lòng cho phép pop-up để xuất báo cáo PDF.");
    return;
  }

  const now = new Date().toLocaleString("vi-VN");
  const html = `<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>${escapeHtml(title)}</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
      color: #0f172a;
      background: #ffffff;
      margin: 0;
      padding: 28px 34px;
      line-height: 1.45;
      font-size: 12px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      border-bottom: 2.5px solid #0f172a;
      padding-bottom: 14px;
      margin-bottom: 20px;
    }
    .brand h1 {
      margin: 0;
      font-size: 20px;
      letter-spacing: 0.04em;
      color: #0f172a;
    }
    .brand p {
      margin: 3px 0 0;
      font-size: 11px;
      color: #475569;
    }
    .meta {
      text-align: right;
      font-size: 11px;
      color: #334155;
    }
    .meta strong { color: #0f172a; }
    .banner {
      padding: 12px 16px;
      border-radius: 6px;
      border: 1px solid #cbd5e1;
      margin-bottom: 18px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .banner-high { background: #fef2f2; border-color: #fca5a5; color: #991b1b; }
    .banner-mod { background: #fffbeb; border-color: #fcd34d; color: #92400e; }
    .banner-low { background: #ecfdf5; border-color: #6ee7b7; color: #065f46; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-bottom: 20px;
    }
    .kpi {
      border: 1px solid #e2e8f0;
      border-radius: 6px;
      padding: 10px 12px;
      background: #f8fafc;
    }
    .kpi .label { font-size: 10px; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi .val { font-size: 17px; font-weight: 700; color: #0f172a; margin-top: 3px; }
    h2 {
      font-size: 13px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #0f172a;
      border-left: 3.5px solid #0284c7;
      padding-left: 9px;
      margin: 20px 0 10px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 16px;
      font-size: 11px;
    }
    th {
      background: #f1f5f9;
      color: #334155;
      text-align: left;
      padding: 7px 8px;
      border-bottom: 1.5px solid #cbd5e1;
      font-weight: 700;
    }
    td {
      padding: 7px 8px;
      border-bottom: 1px solid #e2e8f0;
      vertical-align: top;
    }
    .pill {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 700;
    }
    .pill-high { background: #fee2e2; color: #b91c1c; }
    .pill-mod { background: #fef3c7; color: #b45309; }
    .pill-low { background: #d1fae5; color: #047857; }
    .footer {
      margin-top: 26px;
      padding-top: 12px;
      border-top: 1px solid #cbd5e1;
      font-size: 10px;
      color: #64748b;
    }
    @media print {
      body { padding: 12px 16px; }
      .no-print { display: none; }
    }
  </style>
</head>
<body>
  <div class="header">
    <div class="brand">
      <h1>ONCOVARIANT v2.0 — CLINICAL GENOMIC REPORT</h1>
      <p>Siamese Nucleotide Transformer v2-50M + LoRA (510bp GRCh38) &amp; NCBI ClinVar (4.62M Records)</p>
    </div>
    <div class="meta">
      <div><strong>Ngày xuất báo cáo:</strong> ${escapeHtml(now)}</div>
      <div><strong>Hệ tham chiếu:</strong> Homo_sapiens.GRCh38.p14</div>
      <div><strong>Benchmark:</strong> Unseen Chr 21–22 AUC 0.9330</div>
    </div>
  </div>
  ${bodyHtml}
  <div class="footer">
    <strong>Lưu ý chuyên môn (Research &amp; Clinical Decision Support Disclaimer):</strong> Báo cáo này được sinh tự động bởi hệ thống trí tuệ nhân tạo OncoVariant v2.0 phục vụ mục đích nghiên cứu, sàng lọc bước đầu và hỗ trợ tham khảo lâm sàng. Mọi quyết định chẩn đoán hoặc điều trị cần được xác nhận bởi xét nghiệm chuẩn vàng và bác sĩ di truyền y học.
  </div>
  <script>
    window.onload = function() {
      setTimeout(function() { window.print(); }, 250);
    };
  </script>
</body>
</html>`;

  win.document.open();
  win.document.write(html);
  win.document.close();
}

export function exportPatientClinicalReport(
  patientResult: any,
  profileLabel: string,
  pathogenicityThreshold: number
) {
  if (!patientResult) return;

  const variants = patientResult.variants || [];
  const maxAiRisk =
    variants.length > 0 ? Math.max(...variants.map((v: any) => v.pathogenicity_prob ?? 0)) : 0;
  const bannerClass =
    patientResult.conclusion === "High Risk"
      ? "banner-high"
      : patientResult.conclusion === "Moderate Risk"
        ? "banner-mod"
        : "banner-low";

  const rowsHtml = variants
    .map((v: any) => {
      const cls = String(v.classification || "");
      const pillClass =
        cls.includes("gây bệnh") || cls.includes("Pathogenic") || cls.includes("Nguy cơ cao")
          ? "pill-high"
          : cls.includes("Lành tính") || cls.includes("Benign")
            ? "pill-low"
            : "pill-mod";
      const llrStr =
        v.llr_shift !== null && v.llr_shift !== undefined
          ? `${v.llr_shift > 0 ? "+" : ""}${Number(v.llr_shift).toFixed(3)}`
          : "-";
      return `<tr>
        <td><strong>${escapeHtml(v.gene)}</strong></td>
        <td>${escapeHtml(v.chrom)}:${escapeHtml(v.pos)}</td>
        <td><code>${escapeHtml(v.mutation)}</code></td>
        <td><strong>${v.pathogenicity_prob ?? "N/A"}%</strong></td>
        <td>${escapeHtml(llrStr)}</td>
        <td><span class="pill ${pillClass}">${escapeHtml(cls)}</span></td>
        <td>${escapeHtml(v.description)}</td>
      </tr>`;
    })
    .join("");

  const body = `
    <div class="banner ${bannerClass}">
      <div>
        <div style="font-size:10px;text-transform:uppercase;font-weight:700;">Hồ sơ bệnh nhân</div>
        <div style="font-size:14px;font-weight:700;margin-top:2px;">${escapeHtml(profileLabel || "Uploaded Patient VCF")}</div>
      </div>
      <div style="text-align:right;">
        <div style="font-size:10px;text-transform:uppercase;">Kết luận sàng lọc (Ngưỡng AI ${pathogenicityThreshold}%)</div>
        <div style="font-size:16px;font-weight:800;">${escapeHtml(patientResult.conclusion)}</div>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi"><div class="label">Peak AI Risk Prob</div><div class="val">${maxAiRisk.toFixed(1)}%</div></div>
      <div class="kpi"><div class="label">Cancer Panel Hits</div><div class="val">${escapeHtml(patientResult.driver_hits)}</div></div>
      <div class="kpi"><div class="label">Pathogenic / High Risk</div><div class="val">${escapeHtml(patientResult.pathogenic_count)}</div></div>
      <div class="kpi"><div class="label">VUS (Uncertain)</div><div class="val">${escapeHtml(patientResult.vus_count)}</div></div>
    </div>

    <h2>Bảng phân tích biến thể chi tiết (${variants.length} biến thể)</h2>
    <table>
      <thead>
        <tr>
          <th>Gen</th>
          <th>Vị trí (GRCh38)</th>
          <th>Đột biến</th>
          <th>AI Prob</th>
          <th>Evo LLR</th>
          <th>Phân loại</th>
          <th>Chú giải lâm sàng</th>
        </tr>
      </thead>
      <tbody>
        ${rowsHtml || '<tr><td colspan="7" style="text-align:center;color:#64748b;">Không phát hiện biến thể đáng chú ý.</td></tr>'}
      </tbody>
    </table>
  `;

  openPrintWindow(`OncoVariant_Patient_Report_${profileLabel || "VCF"}`, body);
}

export function exportOffspringClinicalReport(
  offspringResult: any,
  fatherLabel: string,
  motherLabel: string
) {
  if (!offspringResult) return;

  const malePct = (offspringResult.males_viable / Math.max(1, offspringResult.total_viable)) * 100;
  const femalePct = (offspringResult.females_viable / Math.max(1, offspringResult.total_viable)) * 100;
  const bannerClass =
    offspringResult.avg_prs_score >= 0.35 || offspringResult.death_events?.length > 0
      ? "banner-high"
      : offspringResult.avg_prs_score >= 0.12
        ? "banner-mod"
        : "banner-low";

  const pgxRows = (offspringResult.pgx_results || [])
    .map((r: any) => {
      const pillClass = r.phenotype.includes("Poor")
        ? "pill-high"
        : r.phenotype.includes("Intermediate")
          ? "pill-mod"
          : "pill-low";
      return `<tr>
        <td><strong>${escapeHtml(r.gene)}</strong></td>
        <td><span class="pill ${pillClass}">${escapeHtml(r.phenotype)}</span></td>
        <td>${escapeHtml(r.drugs)}</td>
        <td>${escapeHtml(r.recommendation)}</td>
      </tr>`;
    })
    .join("");

  const diseaseRows = (offspringResult.clinvar_diseases || [])
    .map(
      (d: any) => `<tr>
        <td><strong>${escapeHtml(d.gene)}</strong></td>
        <td>${escapeHtml(d.disease)}</td>
        <td>${escapeHtml(d.inheritance)}</td>
        <td><strong>${Number(d.pct_affected).toFixed(1)}%</strong></td>
        <td>${Number(d.pct_carrier).toFixed(1)}%</td>
      </tr>`
    )
    .join("");

  const lethalHtml =
    offspringResult.death_events?.length > 0
      ? `<div class="banner banner-high">
          <div>
            <strong>CẢNH BÁO BIẾN CỐ LIÊN KẾT NST X:</strong> Phát hiện ${offspringResult.death_events.length} phôi nam (XY) mang biến thể gây bệnh liên kết X.<br/>
            <span style="font-size:11px;">${escapeHtml(offspringResult.death_events[0])}</span>
          </div>
        </div>`
      : "";

  const body = `
    <div class="banner ${bannerClass}">
      <div>
        <div style="font-size:10px;text-transform:uppercase;font-weight:700;">Cặp phối ghép mô phỏng di truyền Mendel</div>
        <div style="font-size:13px;font-weight:700;margin-top:3px;">Bố: ${escapeHtml(fatherLabel)}</div>
        <div style="font-size:13px;font-weight:700;margin-top:2px;">Mẹ: ${escapeHtml(motherLabel)}</div>
      </div>
      <div style="text-align:right;">
        <div style="font-size:10px;text-transform:uppercase;">AI Engine</div>
        <div style="font-size:13px;font-weight:800;">${escapeHtml(offspringResult.engine_used || "NT-v2-50M + LoRA")}</div>
      </div>
    </div>

    ${lethalHtml}

    <div class="kpi-grid">
      <div class="kpi"><div class="label">Phôi sống sót</div><div class="val">${offspringResult.total_viable} / ${offspringResult.total_simulations}</div></div>
      <div class="kpi"><div class="label">Tỷ lệ Nam (XY)</div><div class="val">${malePct.toFixed(1)}%</div></div>
      <div class="kpi"><div class="label">Tỷ lệ Nữ (XX)</div><div class="val">${femalePct.toFixed(1)}%</div></div>
      <div class="kpi"><div class="label">Mean AI Cancer Risk</div><div class="val">${Number(offspringResult.avg_prs_score).toFixed(4)}</div></div>
    </div>

    <h2>Dược lý di truyền (Pharmacogenomics)</h2>
    <table>
      <thead>
        <tr>
          <th>Gen</th>
          <th>Kiểu hình chuyển hóa</th>
          <th>Thuốc bị ảnh hưởng</th>
          <th>Khuyến nghị lâm sàng</th>
        </tr>
      </thead>
      <tbody>${pgxRows}</tbody>
    </table>

    <h2>Nguy cơ bệnh lý di truyền (NCBI ClinVar)</h2>
    <table>
      <thead>
        <tr>
          <th>Gen</th>
          <th>Bệnh lý / Hội chứng</th>
          <th>Cơ chế di truyền</th>
          <th>Tỷ lệ mắc bệnh (%)</th>
          <th>Tỷ lệ mang gen (%)</th>
        </tr>
      </thead>
      <tbody>
        ${diseaseRows || '<tr><td colspan="5" style="text-align:center;color:#047857;font-weight:600;">Không phát hiện nguy cơ bệnh lý di truyền gây bệnh ở thế hệ con.</td></tr>'}
      </tbody>
    </table>
  `;

  openPrintWindow("OncoVariant_Offspring_Screening_Report", body);
}
