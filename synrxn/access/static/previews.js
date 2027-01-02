/* Small previews of records that hold no drawable structure: geometries, curves, profiles and text.
 * Every mark comes from the record values. recordPreview(rows) returns { html, caption } or null. */
const PREVIEW = { width: 240, height: 64 };
const SYMBOLS = { 1: 'H', 5: 'B', 6: 'C', 7: 'N', 8: 'O', 9: 'F', 14: 'Si', 15: 'P', 16: 'S', 17: 'Cl', 35: 'Br', 53: 'I' };
const RADII = { H: 0.31, B: 0.84, C: 0.76, N: 0.71, O: 0.66, F: 0.57, Si: 1.11, P: 1.07, S: 1.05, Cl: 1.02, Br: 1.2, I: 1.39 };
const expandedRows = new WeakMap();

function parseJson(value) {
    if (typeof value !== 'string' || !/^\s*[[{]/.test(value)) return value;
    try { return JSON.parse(value); } catch (_) { return value; }
}

/* A record with its JSON columns parsed and the fields of its payload and inputs lifted to the top. */
function expandRow(row) {
    if (!expandedRows.has(row)) {
        const parsed = Object.fromEntries(Object.entries(row).map(([k, v]) => [k, parseJson(v)]));
        expandedRows.set(row, { ...parsed, ...(parsed.inputs_json || {}), ...(parsed.payload || {}) });
    }
    return expandedRows.get(row);
}

const isNumbers = (value) => Array.isArray(value) && value.length > 0 && value.every(Number.isFinite);
const svgFrame = (body) => `<svg class="preview" viewBox="0 0 ${PREVIEW.width} ${PREVIEW.height}" aria-hidden="true">${body}</svg>`;

function scaler(values, from, to) {
    const low = Math.min(...values);
    const span = Math.max(...values) - low;
    return (value) => (span ? from + ((value - low) / span) * (to - from) : (from + to) / 2);
}

function linesSvg(x, lines) {
    const sx = scaler(x, 6, PREVIEW.width - 6);
    const sy = scaler(lines.flat(), PREVIEW.height - 6, 6);
    return svgFrame(lines.map((line, i) => `<polyline class="line l${i % 4}" points="${
        line.map((y, j) => `${sx(x[j]).toFixed(1)},${sy(y).toFixed(1)}`).join(' ')}"/>`).join(''));
}

function barsSvg(values) {
    const step = (PREVIEW.width - 12) / values.length;
    const sy = scaler([0, ...values], 0, PREVIEW.height - 8);
    return svgFrame(values.map((v, i) => `<rect class="bar" x="${(6 + i * step).toFixed(1)}" y="${(PREVIEW.height - 4 - sy(v)).toFixed(1)}"
        width="${Math.max(0.8, step * 0.75).toFixed(1)}" height="${sy(v).toFixed(1)}"/>`).join(''));
}

function scatterSvg(x, y) {
    const sx = scaler(x, 6, PREVIEW.width - 6);
    const sy = scaler(y, PREVIEW.height - 6, 6);
    return svgFrame(x.map((v, i) => `<circle class="dot" cx="${sx(v).toFixed(1)}" cy="${sy(y[i]).toFixed(1)}" r="2"/>`).join(''));
}

function geometrySvg(symbols, positions) {
    // Look along the axis with the least spread, and put the longest one across the page.
    const spread = [0, 1, 2].map((k) => Math.max(...positions.map((p) => p[k])) - Math.min(...positions.map((p) => p[k])));
    const [across, up, depth] = [0, 1, 2].sort((a, b) => spread[b] - spread[a]);
    const scale = Math.min((PREVIEW.width - 20) / (spread[across] || 1), (PREVIEW.height - 14) / (spread[up] || 1), 26);
    const middle = (k) => (Math.max(...positions.map((p) => p[k])) + Math.min(...positions.map((p) => p[k]))) / 2;
    const [ma, mu] = [middle(across), middle(up)];
    const at = positions.map((p) => [PREVIEW.width / 2 + (p[across] - ma) * scale, PREVIEW.height / 2 - (p[up] - mu) * scale]);
    const bonds = [];
    for (let i = 0; i < positions.length; i += 1) {
        for (let j = i + 1; j < positions.length; j += 1) {
            const limit = 1.25 * ((RADII[symbols[i]] || 0.8) + (RADII[symbols[j]] || 0.8));
            if (Math.hypot(...positions[i].map((v, k) => v - positions[j][k])) < limit) {
                bonds.push(`<path class="bond" d="M${at[i].map((v) => v.toFixed(1))}L${at[j].map((v) => v.toFixed(1))}"/>`);
            }
        }
    }
    const atoms = symbols.map((s, i) => i).sort((a, b) => positions[a][depth] - positions[b][depth]).map((i) => `
        <circle class="atom ${/^(H|C|N|O|S|F|Cl|Br)$/.test(symbols[i]) ? symbols[i] : 'other'}" cx="${at[i][0].toFixed(1)}"
            cy="${at[i][1].toFixed(1)}" r="${symbols[i] === 'H' ? 2.4 : 4.2}"/>`);
    return svgFrame(bonds.join('') + atoms.join(''));
}

function trajectoryPreview(rows) {
    const first = rows[0];
    if (!first.trajectory_id) return null;
    const same = rows.filter((r) => r.trajectory_id === first.trajectory_id);
    for (const [xName, yName, caption] of [
        ['elapsed_seconds', 'reference_area_fractions', 'NMR area fractions over time'],
        ['target_elapsed_seconds', 'next_reference_area_fractions', 'NMR area fractions over time'],
        ['elapsed_minutes', 'observed_yield_percent', 'Yield over time'],
        ['time_hours', 'tracking_squared_error', 'Tracking error over time'],
    ]) {
        const points = same.map((r) => [r[xName], [r[yName]].flat()])
            .filter(([x, y]) => Number.isFinite(x) && isNumbers(y)).sort((a, b) => a[0] - b[0]);
        if (points.length < 4) continue;
        return { html: linesSvg(points.map(([x]) => x), points[0][1].map((_, i) => points.map(([, y]) => y[i]))), caption };
    }
    return null;
}

function textPreview(r) {
    const names = (items) => items.map((item) => item.name).join(' + ');
    let words = '';
    if (Array.isArray(r.precursor_formulas) && Array.isArray(r.intended_target_formulas)) {
        words = `${r.precursor_formulas.join(' + ')} → ${r.intended_target_formulas.join(' + ')}`;
    } else if (Array.isArray(r.reaction_compounds_json)) {
        const side = (type) => names(r.reaction_compounds_json.filter((c) => c.type === type));
        words = `${side('reactant')} → ${side('product')}`;
    } else if (r.substrate_1_name && r.substrate_2_name) words = `${r.substrate_1_name} + ${r.substrate_2_name}${r.solvent_name ? ` in ${r.solvent_name}` : ''}`;
    else if (Array.isArray(r.chemical_names)) words = r.chemical_names.join(', ');
    else if (r.passages?.[0]?.text) words = r.passages[0].text;
    else if (r.candidate_record?.entities?.length) words = [...new Set(r.candidate_record.entities.map((e) => e.text))].slice(0, 4).join(', ');
    else if (r.formula && r.configuration_count) words = `${r.formula}, ${r.configuration_count} geometries`;
    return words ? { html: `<span class="preview-text">${esc(words)}</span>`, caption: '' } : null;
}

function recordPreview(rawRows, withText = true) {
    const rows = rawRows.map(expandRow);
    const r = rows[0];
    if (!r) return null;
    const positions = r.ts_positions_A || r.reactant_positions_A;
    const symbols = r.elements || r.atomic_numbers?.map?.((z) => SYMBOLS[z] || String(z));
    if (Array.isArray(positions) && Array.isArray(symbols) && positions.length === symbols.length && positions.every(isNumbers)) {
        return { html: geometrySvg(symbols, positions), caption: r.ts_positions_A ? 'Transition-state geometry' : 'Reactant geometry' };
    }
    const curves = r.concentration_trajectories;
    if (isNumbers(r.time_values) && Array.isArray(curves) && curves.length === r.time_values.length && curves.every(isNumbers)) {
        return { html: linesSvg(r.time_values, curves[0].map((_, i) => curves.map((point) => point[i]))), caption: 'Concentrations over time' };
    }
    const trajectory = trajectoryPreview(rows);
    if (trajectory) return trajectory;
    if (isNumbers(r.feed_molecular_composition)) return { html: barsSvg(r.feed_molecular_composition), caption: 'Feed composition' };
    const pairs = rows.filter((p) => Number.isFinite(p.STY) && Number.isFinite(p.Yield));
    if (pairs.length > 3) return { html: scatterSvg(pairs.map((p) => p.STY), pairs.map((p) => p.Yield)), caption: 'Yield against STY' };
    return withText ? textPreview(r) : null;
}
