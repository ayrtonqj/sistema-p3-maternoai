const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/**
 * Inyecta el chunk pHYs justo después de IHDR (offset 33) para fijar 600 DPI reales (23622 px/m).
 */
function injectPngDpi(pngBytes: Uint8Array, dpi = 600): Uint8Array {
  const ihdrEnd = 33;
  if (pngBytes.length < ihdrEnd) return pngBytes;

  const ppu = Math.round(dpi / 0.0254); // 600 DPI -> 23622 px/m
  const physChunk = new Uint8Array(21);
  const view = new DataView(physChunk.buffer);
  view.setUint32(0, 9, false); // longitud de datos
  physChunk[4] = 0x70; // 'p'
  physChunk[5] = 0x48; // 'H'
  physChunk[6] = 0x59; // 'Y'
  physChunk[7] = 0x73; // 's'
  view.setUint32(8, ppu, false);
  view.setUint32(12, ppu, false);
  physChunk[16] = 1; // unidad = metros
  const crc = crc32(physChunk.subarray(4, 17));
  view.setUint32(17, crc, false);

  const out = new Uint8Array(pngBytes.length + physChunk.length);
  out.set(pngBytes.subarray(0, ihdrEnd), 0);
  out.set(physChunk, ihdrEnd);
  out.set(pngBytes.subarray(ihdrEnd), ihdrEnd + physChunk.length);
  return out;
}

async function canvasTo600DpiBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  const rawBlob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("No se pudo generar PNG"))), "image/png");
  });
  const buf = new Uint8Array(await rawBlob.arrayBuffer());
  const withDpi = injectPngDpi(buf, 600);
  const copy = new Uint8Array(withDpi.length);
  copy.set(withDpi);
  return new Blob([copy.buffer], { type: "image/png" });
}

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function resolveSvgCssVariables(svgText: string): string {
  return svgText
    .replace(/var\(--text\)/g, "#0f172a")
    .replace(/var\(--muted\)/g, "#475569")
    .replace(/var\(--border\)/g, "#cbd5e1")
    .replace(/var\(--surface-alt\)/g, "#f1f5f9")
    .replace(/var\(--surface\)/g, "#ffffff")
    .replace(/var\(--primary\)/g, "#0f2c59");
}

/**
 * Exporta un gráfico SVG a PNG a 600 DPI reales (~3900 px de ancho) con título y fondo blanco editorial.
 */
export async function exportSvgChartToPng600(
  containerEl: HTMLElement | null,
  title: string,
  filename: string
): Promise<void> {
  if (!containerEl) return;
  const svg = containerEl.querySelector("svg");
  if (!svg) return;

  const vb = svg.viewBox.baseVal;
  const srcW = vb && vb.width > 0 ? vb.width : svg.clientWidth || 600;
  const srcH = vb && vb.height > 0 ? vb.height : svg.clientHeight || 300;

  // 6.5 pulgadas a 600 DPI = 3900 px de ancho
  const outW = 3900;
  const padX = 160;
  const titleAreaH = 230;
  const padBottom = 110;
  const drawW = outW - padX * 2;
  const drawH = Math.round((drawW * srcH) / srcW);
  const outH = titleAreaH + drawH + padBottom;

  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.setAttribute("width", String(drawW));
  clone.setAttribute("height", String(drawH));
  if (!clone.getAttribute("viewBox")) {
    clone.setAttribute("viewBox", `0 0 ${srcW} ${srcH}`);
  }

  const rawXml = new XMLSerializer().serializeToString(clone);
  const resolvedXml = resolveSvgCssVariables(rawXml);
  const svgBlob = new Blob([resolvedXml], { type: "image/svg+xml;charset=utf-8" });
  const svgUrl = URL.createObjectURL(svgBlob);

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = () => reject(new Error("Error al rasterizar SVG"));
      i.src = svgUrl;
    });

    const canvas = document.createElement("canvas");
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext("2d")!;

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, outW, outH);

    // Título editorial y subtítulo 600 DPI
    ctx.fillStyle = "#0f2c59";
    ctx.font = "bold 92px Calibri, Arial, sans-serif";
    ctx.fillText(title, padX, 125);

    ctx.fillStyle = "#64748b";
    ctx.font = "46px Calibri, Arial, sans-serif";
    ctx.fillText("MaternoAI (INV-03) — Figura científica exportada a 600 DPI", padX, 185);

    ctx.strokeStyle = "#0f2c59";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(padX, 205);
    ctx.lineTo(outW - padX, 205);
    ctx.stroke();

    ctx.drawImage(img, padX, titleAreaH, drawW, drawH);

    const pngBlob = await canvasTo600DpiBlob(canvas);
    triggerDownload(pngBlob, `${filename}_600dpi.png`);
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}

/**
 * Renderiza cualquier tabla en un lienzo de alta resolución a 600 DPI reales (3900 px de ancho).
 */
export async function exportTableToPng600(
  title: string,
  columns: string[],
  rows: Array<Array<string | number | boolean | null | undefined>>,
  filename: string
): Promise<void> {
  if (!columns.length) return;

  const scale = 3; // Base 1300 * 3 = 3900 px (~6.5 in @ 600 DPI)
  const baseW = 1300;
  const padX = 36;
  const usableW = baseW - padX * 2;
  const headerTop = 76;
  const rowH = 30;
  const hdrH = 36;
  const maxRows = Math.min(rows.length, 60);
  const footerH = rows.length > maxRows ? 34 : 20;
  const baseH = headerTop + hdrH + maxRows * rowH + footerH + 20;

  const canvas = document.createElement("canvas");
  canvas.width = baseW * scale;
  canvas.height = baseH * scale;
  const ctx = canvas.getContext("2d")!;
  ctx.scale(scale, scale);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, baseW, baseH);

  // Encabezado del documento
  ctx.fillStyle = "#0f2c59";
  ctx.font = "bold 20px Calibri, Arial, sans-serif";
  ctx.fillText(title, padX, 34);

  ctx.fillStyle = "#64748b";
  ctx.font = "12px Calibri, Arial, sans-serif";
  ctx.fillText(`MaternoAI (INV-03) — Tabla exportada a 600 DPI (${rows.length} filas)`, padX, 54);

  // Calcular anchos proporcionales de columna
  const weights = columns.map((col, ci) => {
    let maxLen = col.length;
    for (let ri = 0; ri < maxRows; ri++) {
      const v = String(rows[ri]?.[ci] ?? "");
      if (v.length > maxLen) maxLen = v.length;
    }
    return Math.min(36, Math.max(8, maxLen + 2));
  });
  const totalWeight = weights.reduce((a, b) => a + b, 0);
  const colWidths = weights.map((w) => (w / totalWeight) * usableW);

  // Cabecera de tabla
  ctx.fillStyle = "#eff6ff";
  ctx.fillRect(padX, headerTop, usableW, hdrH);

  ctx.strokeStyle = "#0f2c59";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(padX, headerTop);
  ctx.lineTo(padX + usableW, headerTop);
  ctx.moveTo(padX, headerTop + hdrH);
  ctx.lineTo(padX + usableW, headerTop + hdrH);
  ctx.stroke();

  ctx.fillStyle = "#0f2c59";
  ctx.font = "bold 12px Calibri, Arial, sans-serif";
  let xCursor = padX;
  columns.forEach((col, ci) => {
    const cw = colWidths[ci];
    const txt = col.length > 24 ? `${col.slice(0, 22)}…` : col;
    ctx.fillText(txt, xCursor + 8, headerTop + 22);
    xCursor += cw;
  });

  // Filas
  for (let ri = 0; ri < maxRows; ri++) {
    const y = headerTop + hdrH + ri * rowH;
    if (ri % 2 === 1) {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(padX, y, usableW, rowH);
    }

    ctx.strokeStyle = ri === maxRows - 1 ? "#0f2c59" : "#e2e8f0";
    ctx.lineWidth = ri === maxRows - 1 ? 2 : 1;
    ctx.beginPath();
    ctx.moveTo(padX, y + rowH);
    ctx.lineTo(padX + usableW, y + rowH);
    ctx.stroke();

    xCursor = padX;
    for (let ci = 0; ci < columns.length; ci++) {
      const cw = colWidths[ci];
      const rawVal = String(rows[ri]?.[ci] ?? "—");
      const maxChars = Math.max(6, Math.floor((cw - 14) / 6.5));
      const txt = rawVal.length > maxChars ? `${rawVal.slice(0, maxChars - 1)}…` : rawVal;
      ctx.fillStyle = ci === 0 ? "#0f172a" : "#1e293b";
      ctx.font = ci === 0 ? "bold 11.5px Calibri, Arial, sans-serif" : "11.5px Calibri, Arial, sans-serif";
      ctx.fillText(txt, xCursor + 8, y + 19);
      xCursor += cw;
    }
  }

  if (rows.length > maxRows) {
    ctx.fillStyle = "#64748b";
    ctx.font = "italic 11px Calibri, Arial, sans-serif";
    ctx.fillText(`* Mostrando ${maxRows} de ${rows.length} filas en imagen; use "Excel (.xlsx)" para la tabla completa.`, padX, headerTop + hdrH + maxRows * rowH + 22);
  }

  const pngBlob = await canvasTo600DpiBlob(canvas);
  triggerDownload(pngBlob, `${filename}_600dpi.png`);
}

/**
 * Solicita al backend FastAPI un Excel (.xlsx) estilizado con openpyxl para la tabla actual.
 */
export async function exportTableToExcel(
  title: string,
  columns: string[],
  rows: Array<Array<string | number | boolean | null | undefined>>,
  filename: string
): Promise<void> {
  const base = import.meta.env.VITE_API_URL ?? "";
  const res = await fetch(`${base}/api/v1/reports/export/table-excel`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, filename, columns, rows }),
  });
  if (!res.ok) {
    throw new Error(`Error al exportar Excel (${res.status})`);
  }
  const blob = await res.blob();
  triggerDownload(blob, `${filename}.xlsx`);
}
