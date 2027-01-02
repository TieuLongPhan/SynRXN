/* SynRXN Explorer. Pages are addressed by URL hash:
 *   #/?family=&task=&source=&licence=&q=   dataset catalogue
 *   #/panels                               evaluation panels
 *   #/table/<namespace>/<table_key>        one dataset
 *   #/panel/<task>/<panel>                 one evaluation panel
 *   #/leaderboards, #/leaderboard/<task>/<dataset>
 *   #/api/<endpoint>                       API reference
 */
const main = document.getElementById('main');
const $ = (selector, root = main) => root.querySelector(selector);
const catalog = {
    summary: null, tables: [], panels: [], tasks: new Map(), tasksOf: new Map(), sort: 'title', desc: false,
};
let view = null; // state of the open dataset or panel
let routeToken = 0;

const esc = (value) => String(value ?? '').replace(/[&<>'"]/g, (c) => `&#${c.charCodeAt(0)};`);
const num = (value) => Number(value || 0).toLocaleString('en-US');
const plural = (n, word) => `${num(n)} ${word}${n === 1 ? '' : 's'}`;
const text = (value) => (value !== null && typeof value === 'object' ? JSON.stringify(value) : String(value ?? ''));
const isEmpty = (value) => value === null || value === undefined || value === '';
const keyOf = (t) => `${t.namespace}:${t.table_key}`;
const path = (value) => String(value).split('/').map(encodeURIComponent).join('/');
const tableUrl = (t) => `#/table/${path(t.namespace)}/${path(t.table_key)}`;
const panelUrl = (p) => `#/panel/${path(p.task)}/${path(p.panel)}`;
const familyName = (id) => id.charAt(0).toUpperCase() + id.slice(1);
const familyOf = (id) => catalog.summary.families.find((f) => f.family_id === id);
const taskTitle = (id) => catalog.tasks.get(id)?.title || id;

function catalogUrl(params) {
    const query = new URLSearchParams(Object.entries(params).filter(([, v]) => v));
    return `#/datasets${query.size ? `?${query}` : ''}`;
}

async function api(endpoint, params = {}) {
    const url = new URL(`/api/v1/${endpoint}`, location.origin);
    for (const [key, value] of Object.entries(params)) {
        for (const item of [value].flat()) if (!isEmpty(item)) url.searchParams.append(key, item);
    }
    const response = await fetch(url);
    if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new Error(typeof body.detail === 'string' ? body.detail : `The server returned HTTP ${response.status}.`);
    }
    return response.json();
}

/* ---------- Catalogue ---------- */

const familyIndex = (id) => catalog.summary.families.findIndex((f) => f.family_id === id);
const familyHue = (id) => `--h:${Math.round(185 + familyIndex(id) * 30) % 360}`;
const sizeStep = (rows) => (rows >= 1e5 ? 4 : rows >= 1e4 ? 3 : rows >= 1e3 ? 2 : 1);
const taskLabel = (id) => `<span class="task-label" style="${familyHue(catalog.tasks.get(id)?.family_id)}">${esc(taskTitle(id))}</span>`;

/* One tile per dataset, one column per family; shade encodes the number of rows. */
function mapHtml(current) {
    const columns = catalog.summary.families.map((f) => {
        const tables = catalog.tables.filter((t) => (catalog.tasksOf.get(keyOf(t)) || [])
            .some((id) => catalog.tasks.get(id)?.family_id === f.family_id)).sort((a, b) => b.stored_rows - a.stored_rows);
        const active = f.family_id === current.family;
        return `<div class="map-family" style="${familyHue(f.family_id)}">
            <div class="tiles" aria-hidden="true">${tables.map((t) => `<a tabindex="-1" class="tile s${sizeStep(t.stored_rows)}" href="${esc(tableUrl(t))}"
                data-key="${esc(keyOf(t))}" data-family="${esc(f.family_id)}"></a>`).join('')}</div>
            <a class="map-label" ${active ? 'aria-current="true"' : ''} title="${esc(f.title)}"
                href="${esc(catalogUrl({ ...current, family: active ? '' : f.family_id, task: '' }))}">
                ${esc(familyName(f.family_id))} <span>${f.table_count}</span></a></div>`;
    }).join('');
    return `<section class="map" aria-label="Datasets by family">
        <div class="map-columns">${columns}</div>
        <div class="map-key"><span id="map-readout">Each tile is a dataset. Choose a family to filter.</span>
            <span class="shades">Rows <i class="tile s1"></i>under 1k <i class="tile s2"></i>1k+ <i class="tile s3"></i>10k+ <i class="tile s4"></i>100k+</span></div>
    </section>`;
}

function releaseHtml() {
    const { version, docs_available: docs, build_info: build } = catalog.summary;
    const built = String(build?.created_at || '').match(/^(\d{4}-\d\d-\d\d)T(\d\d:\d\d).*(?:Z|\+00:00)$/);
    return `<span>Version: ${docs ? `<a href="/docs/whats_new.html">v${esc(version)}</a>` : `<b>v${esc(version)}</b>`}</span>
        ${built ? `<span>Database built: <b>${built[1]} ${built[2]} UTC</b></span>` : ''}`;
}

function renderCatalogue(params) {
    const current = Object.fromEntries(['family', 'task', 'source', 'licence', 'q'].map((k) => [k, params.get(k) || '']));
    const { summary } = catalog;
    const { counts } = summary;
    const family = familyOf(current.family);
    const tasks = family ? summary.tasks.filter((t) => t.family_id === family.family_id) : [];
    main.innerHTML = `
        <div class="page">
            ${family ? '' : '<h1 class="page-title">Datasets</h1>'}
            ${mapHtml(current)}
            ${family ? `<section class="family-head" style="${familyHue(family.family_id)}">
                <h1>${esc(family.title)}</h1><p class="lede">${esc(family.metadata?.scope || '')}</p>
                <div class="task-filter" role="group" aria-label="Filter by task">${tasks.map((t) => `<a ${t.task_id === current.task ? 'aria-current="true"' : ''}
                    href="${esc(catalogUrl({ ...current, task: t.task_id === current.task ? '' : t.task_id }))}">${esc(t.title)} <span>${t.table_count}</span></a>`).join('')}</div>
            </section>` : ''}
            <div class="list-bar">
                <input id="find" class="control" type="search" value="${esc(current.q)}"
                    placeholder="Find a dataset by name, key or task" aria-label="Find a dataset">
                <select id="source" class="control" aria-label="Collection"><option value="">All collections</option>
                    ${[...new Set(catalog.tables.map((t) => t.namespace))].map((ns) => `<option value="${esc(ns)}" ${ns === current.source ? 'selected' : ''}>${esc(familyName(ns))}</option>`).join('')}</select>
                <select id="licence" class="control" aria-label="License"><option value="">All licenses</option>
                    ${Object.entries(summary.licenses).map(([name, n]) => `<option value="${esc(name)}"
                        ${name === current.licence ? 'selected' : ''}>${esc(name)} (${n})</option>`).join('')}</select>
                <output id="count"></output>
            </div>
            <div class="scroll-x" id="list"></div>
        </div>`;

    const columns = [['title', 'Dataset'], ['task', 'Tasks'], ['stored_rows', 'Rows'], ['effective_license_expression', 'License']];
    const sortValue = (t) => (catalog.sort === 'task' ? taskTitle(catalog.tasksOf.get(keyOf(t))?.[0] || '') : t[catalog.sort] ?? '');

    function renderList() {
        const needles = current.q.toLowerCase().split(/\s+/).filter(Boolean);
        const rows = catalog.tables.filter((t) => {
            const ids = catalog.tasksOf.get(keyOf(t)) || [];
            if (current.source && t.namespace !== current.source) return false;
            if (current.licence && (t.effective_license_expression || 'Unspecified') !== current.licence) return false;
            if (current.task && !ids.includes(current.task)) return false;
            if (current.family && !ids.some((id) => catalog.tasks.get(id)?.family_id === current.family)) return false;
            const haystack = `${t.title} ${keyOf(t)} ${ids.map(taskTitle).join(' ')}`.toLowerCase();
            return needles.every((needle) => haystack.includes(needle));
        }).sort((a, b) => {
            const [x, y] = [sortValue(a), sortValue(b)];
            return (typeof x === 'number' ? x - y : String(x).localeCompare(String(y))) * (catalog.desc ? -1 : 1);
        });
        const shown = new Set(rows.map(keyOf));
        main.querySelectorAll('.tile[data-key]').forEach((tile) => tile.classList.toggle('off',
            !shown.has(tile.dataset.key) || Boolean(current.family && tile.dataset.family !== current.family)));
        $('#count').textContent = plural(rows.length, 'dataset');
        $('#list').innerHTML = !rows.length
            ? '<p class="message">No dataset matches these filters. <a href="#/datasets">Clear filters</a></p>'
            : `<table class="list datasets"><thead><tr><th>Example</th>${columns.map(([id, label]) => `
                <th class="${id === 'stored_rows' ? 'num' : ''}" ${catalog.sort === id ? `aria-sort="${catalog.desc ? 'descending' : 'ascending'}"` : ''}>
                <button type="button" data-sort="${id}">${label}${catalog.sort === id ? (catalog.desc ? ' ↓' : ' ↑') : ''}</button></th>`).join('')}
                </tr></thead><tbody>${rows.map((t) => {
                    const ids = catalog.tasksOf.get(keyOf(t)) || [];
                    return `<tr data-href="${esc(tableUrl(t))}"><td class="example" data-sample="${esc(keyOf(t))}"></td>
                        <td class="name"><a href="${esc(tableUrl(t))}">${esc(t.title || t.table_key)}</a><div class="key mono">${esc(t.table_key)}</div></td>
                        <td class="tasks">${ids.map(taskLabel).join('')}</td>
                        <td class="num">${num(t.stored_rows)}</td>
                        <td class="licence" title="${esc(t.effective_license_expression)}">${esc(t.effective_license_expression)}</td></tr>`;
                }).join('')}</tbody></table>`;
        sampleObserver.disconnect();
        main.querySelectorAll('[data-sample]').forEach((cell) => sampleObserver.observe(cell));
    }
    renderList();

    $('#find').addEventListener('input', (event) => {
        current.q = event.target.value;
        history.replaceState(null, '', catalogUrl(current));
        main.querySelectorAll('.map-label, .task-filter a').forEach((a) => { // keep filter links in step with the text
            const query = new URLSearchParams(a.hash.split('?')[1] || '');
            query.delete('q');
            a.href = catalogUrl({ ...Object.fromEntries(query), q: current.q });
        });
        renderList();
    });
    for (const id of ['source', 'licence']) {
        $(`#${id}`).addEventListener('change', (event) => {
            current[id] = event.target.value;
            history.replaceState(null, '', catalogUrl(current));
            renderCatalogue(new URLSearchParams(location.hash.split('?')[1] || ''));
            $(`#${id}`).focus();
        });
    }
    $('#list').addEventListener('click', (event) => {
        const id = event.target.closest('[data-sort]')?.dataset.sort;
        if (id) {
            catalog.desc = catalog.sort === id ? !catalog.desc : id === 'stored_rows';
            catalog.sort = id;
            renderList();
            $(`[data-sort="${id}"]`).focus();
        } else if (!event.target.closest('a') && !String(getSelection())) {
            const href = event.target.closest('[data-href]')?.dataset.href;
            if (href) location.hash = href;
        }
    });
    const readout = $('#map-readout');
    const hint = readout.textContent;
    $('.map-columns').addEventListener('mouseover', (event) => {
        const table = catalog.tables.find((t) => keyOf(t) === event.target.dataset.key);
        readout.textContent = table ? `${table.title || table.table_key}, ${plural(table.stored_rows, 'row')}` : hint;
    });
    $('.map-columns').addEventListener('mouseleave', () => { readout.textContent = hint; });
}

/* ---------- Opening page ---------- */

const ICONS = {
    datasets: '<rect x="3.500" y="4.500" width="17" height="15" rx="2"/><path d="M3.500 9.500h17M3.500 14.500h17M9.500 9.500v10"/>',
    boards: '<path d="M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0V4ZM7 6H4v1a3 3 0 0 0 3 3M17 6h3v1a3 3 0 0 1-3 3"/>',
    metrics: '<path d="M17.500 5h-11l5.500 7-5.500 7h11"/>',
};

async function renderHome() {
    const { counts, docs_available: docs } = catalog.summary;
    let boards = 0;
    try { boards = (await loadBoard()).evaluations.length; } catch (_) { /* the page works without the leaderboards */ }
    const feature = (icon, title, text, href, label) => `<div class="feature"><span class="badge"><svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[icon]}</svg></span>
        <h2>${title}</h2><p>${text}</p><a class="more" href="${esc(href)}">${esc(label)}</a></div>`;
    main.innerHTML = `
        <section class="hero"><div class="hero-inner">
            <div>
                <h1 aria-label="SynRXN"><span class="wordmark" aria-hidden="true">S<svg class="logo-y" viewBox="0 0 48 72"><path class="ink" stroke-width="7.800" d="M7 5 25 45M42 5 16 71"/><circle class="a" cx="7" cy="5" r="7.500"/><circle class="b" cx="42" cy="5" r="7.500"/></svg>n<svg class="logo-r" viewBox="0 0 56 70"><path class="a" fill-rule="evenodd" d="M0 0H37L53 23 38 46H14V70H0ZM40.5 23.0 34.2 33.8 21.8 33.8 21.8 12.2 34.2 12.2Z"/><path class="a" d="M20 44H36L56 70H39Z"/></svg><svg class="logo-x" viewBox="0 0 76 74"><path class="line b" d="M10 64 30.800 43.900M45.200 30.100 66 10"/><circle class="b" cx="10" cy="64" r="10"/><circle class="b" cx="66" cy="10" r="10"/><path class="line a" d="M10 10 66 64"/><circle class="a" cx="10" cy="10" r="10"/><circle class="a" cx="66" cy="64" r="10"/><path class="ink" stroke-width="6" stroke-linecap="round" d="M12 -7C22 -27 50 -28 62 -11"/><path class="head" d="M68 -2 51.500 -9.500 66 -19Z"/></svg><svg class="logo-n" viewBox="0 0 62 70"><path class="b" opacity=".3" d="M0 17V0H12L24.900 17ZM47 17V0H61V17Z"/><path class="b" d="M0 17H24.900L47 46V17H61V70H49L14 24V70H0Z"/></svg></span></h1>
                <p class="subtitle">Open benchmark and curated data for computational reaction modeling</p>
                <div class="actions">
                    <a class="pill primary" href="${docs ? '/docs/getting_started.html' : '#/datasets'}">Get started</a>
                    <a class="pill" href="#/datasets">Browse datasets</a>
                    <a class="pill" href="#/leaderboards">Leaderboards</a>
                    <a class="pill" href="${REPO}" target="_blank" rel="noopener">GitHub</a>
                </div>
                <p class="release">${releaseHtml()}</p>
            </div>
            <figure id="specimen" class="specimen"><div class="specimen-drawing"></div>
                <figcaption><span></span><button type="button" class="text-btn">Another reaction</button></figcaption></figure>
        </div></section>
        <div class="home-body">
            <p class="about">SynRXN collects ${counts.admitted_tables} published reaction datasets in one database and prepares them for machine learning. Tasks range from atom mapping to reactor control. For each of the ${counts.tasks} tasks, SynRXN defines the metrics, the splits and the controls used to compare methods.</p>
            <p class="band">The explorer, the Python library and the REST API read the same database. Open a dataset to see its records and reaction drawings, export rows as CSV or JSON, and copy the code that selects them.</p>
        </div>
        <section class="features"><div class="features-inner">
            ${feature('datasets', 'Published datasets', `${counts.admitted_tables} datasets in one DuckDB database. Every dataset lists its source and license, and reaction structures are drawn in the browser.`, '#/datasets', 'Browse datasets')}
            ${feature('boards', 'Panels and leaderboards', `${catalog.panels.length} evaluation panels fix the splits used for scoring.${boards ? ` ${boards} leaderboards rank a method, an alternative and a control on the same test examples.` : ''}`, boards ? '#/leaderboards' : '#/panels', boards ? 'See the leaderboards' : 'See the panels')}
            ${feature('metrics', 'Metrics and splits', `Each of the ${counts.tasks} tasks has metrics with written formulas, a split protocol that keeps related records together, and controls fitted on training data only.`, docs ? '/docs/task_evaluation.html#metric-definitions' : '#/panels', docs ? 'Read the metric definitions' : 'See the panels')}
        </div></section>
        <div class="home-end"><a class="pill primary" href="${docs ? '/docs/getting_started.html' : '#/datasets'}">Get started</a></div>`;
    $('#specimen button').addEventListener('click', showSpecimen);
    showSpecimen();
}

/* ---------- Example drawings ---------- */

const samples = new Map(); // dataset key -> promise of { smiles }, a record preview, or null
const sampleObserver = new IntersectionObserver((entries) => entries.forEach(async ({ isIntersecting, target }) => {
    if (!isIntersecting) return;
    sampleObserver.unobserve(target);
    const key = target.dataset.sample;
    if (!samples.has(key)) samples.set(key, findSample(key).catch(() => null));
    const sample = await samples.get(key);
    if (sample?.smiles) target.innerHTML = `<img alt="" src="${esc(svgUrl(sample.smiles, 340, 106))}">`;
    else if (sample) target.innerHTML = previewHtml(sample);
}), { rootMargin: '200px' });

const previewHtml = ({ html, caption }) => `<div class="preview-box">${html}${caption ? `<small>${esc(caption)}</small>` : ''}</div>`;

/* The server answers unparsable input with a placeholder image, so check the drawing itself. */
async function canDraw(smiles) {
    if (smiles.length > 1500) return false;
    const response = await fetch(svgUrl(smiles, 340, 106));
    return response.ok && !/Could not parse|Unable to render|is not installed|Empty chemical/.test(await response.text());
}

async function findSample(key) {
    const table = catalog.tables.find((t) => keyOf(t) === key);
    if (!table?.readable) return null;
    const page = await api('table/rows', { namespace: table.namespace, table_key: table.table_key, limit: 5 });
    const chem = structureColumns(page);
    const candidates = page.rows.flatMap((row) => drawable(row, chem).slice(0, 2)).map(([, s]) => withoutMaps(s))
        .sort((a, b) => b.includes('>') - a.includes('>') || a.split('.').length - b.split('.').length || a.length - b.length);
    for (const smiles of candidates.slice(0, 3)) if (await canDraw(smiles)) return { smiles };
    const long = page.rows[0] && (expandRow(page.rows[0]).trajectory_id || 'STY' in expandRow(page.rows[0]));
    const rows = long ? (await api('table/rows', { namespace: table.namespace, table_key: table.table_key, limit: 100 })).rows : page.rows;
    return recordPreview(rows);
}

/* Like an opened record: CDK Depict, or local RDKit if the visitor chose it or CDK does not answer. */
function drawSpecimen(figure, smiles) {
    figure.dataset.smiles = smiles;
    const box = $('.specimen-drawing', figure);
    const local = () => {
        box.classList.remove('cdk');
        box.innerHTML = `<img alt="Reaction ${esc(smiles)}" title="Drawn by local RDKit" src="${esc(svgUrl(smiles, 560, 170))}">`;
    };
    if (prefersLocal()) { local(); return; }
    box.classList.add('cdk');
    box.innerHTML = `<img alt="Reaction ${esc(smiles)}" title="Drawn by CDK Depict" referrerpolicy="no-referrer" src="${esc(cdkUrl(smiles))}">`;
    $('img', box).addEventListener('error', () => { if (figure.dataset.smiles === smiles) local(); }, { once: true });
}

async function showSpecimen() {
    const figure = $('#specimen');
    const button = $('button', figure);
    button.disabled = true;
    try {
        for (let attempt = 0; attempt < 8; attempt += 1) {
            // Many datasets hold no plain reactions, so the last attempts use one that does.
            const table = (attempt > 4 && catalog.tables.find((t) => t.table_key === 'yield/hitea'))
                || catalog.tables[Math.floor(Math.random() * catalog.tables.length)];
            if (!table.readable) continue;
            const offset = Math.floor(Math.random() * Math.max(1, table.stored_rows - 20));
            const page = await api('table/rows', { namespace: table.namespace, table_key: table.table_key, limit: 20, offset });
            const chem = structureColumns(page);
            const found = page.rows.map((row) => withoutMaps(drawable(row, chem)[0]?.[1] || ''))
                .find((s) => s && isReaction(s) && !s.includes('[H]') && s.length > 35 && s.length < 130 && s.split('.').length <= 4);
            if (!found || !(await canDraw(found))) continue;
            if (!figure.isConnected) return;
            drawSpecimen(figure, found);
            $('figcaption span', figure).innerHTML = `From <a href="${esc(tableUrl(table))}">${esc(table.title || table.table_key)}</a>`;
            return;
        }
    } catch (_) { /* decorative: the catalogue works without it */ } finally { button.disabled = false; }
}

/* Grouped by family and task, in the order of the taxonomy figure. */
function renderPanels() {
    const families = sortedFamilies().map(({ family_id: id }) => ({
        id, tasks: familyTasks(id).map(({ task_id: task }) => ({ task, panels: catalog.panels.filter((p) => p.task === task) })).filter((t) => t.panels.length),
    })).filter((f) => f.tasks.length);
    const sources = (p) => (p.sources || []).map((s) => `<div><a href="${esc(tableUrl(s))}">${esc(s.title || s.table_key)}</a> <span class="muted">${num(s.stored_rows)} rows</span></div>`).join('');
    const haystack = (p) => [p.panel, shortTask(p.task), taskTitle(p.task), familyTitle(p.family_id),
        ...(p.sources || []).map((s) => `${s.title} ${s.table_key}`)].join(' ').toLowerCase();
    document.title = 'Evaluation panels · SynRXN';
    main.innerHTML = `
        <div class="page">
            <h1>Evaluation panels</h1>
            <p class="lede">A panel is a dataset prepared for one task, with the splits used for scoring. Open one to see its rows and the code that loads it.</p>
            <div class="list-bar">
                <input id="find-panel" class="control" type="search" placeholder="Find a panel by name, task or dataset" aria-label="Find a panel">
                <select id="panel-family" class="control" aria-label="Task family"><option value="">All families</option>
                    ${families.map((f) => `<option value="${esc(f.id)}">${esc(familyTitle(f.id))}</option>`).join('')}</select>
                <output id="panel-count"></output>
            </div>
            <div id="panel-list"></div>
        </div>`;
    const show = () => {
        const needles = $('#find-panel').value.toLowerCase().split(/\s+/).filter(Boolean);
        const only = $('#panel-family').value;
        let count = 0;
        $('#panel-list').innerHTML = families.filter((f) => !only || f.id === only).map((f) => {
            const rows = f.tasks.map(({ task, panels }) => {
                const shown = panels.filter((p) => needles.every((needle) => haystack(p).includes(needle)));
                count += shown.length;
                return shown.length ? `<tbody>${shown.map((p, i) => `<tr>${i ? '' : `<th scope="rowgroup" rowspan="${shown.length}">${esc(shortTask(task))}</th>`}
                    <td class="mono"><a href="${esc(panelUrl(p))}">${esc(p.panel)}</a></td><td>${sources(p)}</td>
                    <td>${esc(Object.keys(p.split_schemes || {}).join(', ').replaceAll('_', ' ')) || '<span class="muted">None</span>'}</td></tr>`).join('')}</tbody>` : '';
            }).join('');
            return rows && `<section class="family panel-family" style="${familyStyle(f.id)}"><h2>${familyIcon(f.id)}${esc(familyTitle(f.id))}</h2>
                <div class="scroll-x"><table class="list"><thead><tr><th>Task</th><th>Panel</th><th>Dataset</th><th>Splits</th></tr></thead>${rows}</table></div></section>`;
        }).join('') || '<p class="message">No panel matches.</p>';
        $('#panel-count').textContent = plural(count, 'panel');
    };
    show();
    $('#find-panel').addEventListener('input', show);
    $('#panel-family').addEventListener('change', show);
}

/* ---------- Leaderboards ---------- */

const board = { data: null };
const REPO = 'https://github.com/TieuLongPhan/SynRXN';

async function loadBoard() {
    if (!board.data) {
        const response = await fetch('/static/leaderboard.json?v=1.6.0-68');
        if (!response.ok) throw new Error('Leaderboards are not available');
        board.data = await response.json();
    }
    return board.data;
}

/* Names, order, colors and glyphs of the task taxonomy figure in the paper. */
const ATLAS = {
    mechanisms: {
        name: 'Mechanisms & networks', color: '#17324D',
        icon: '<g transform="scale(1 -1)"><path stroke-width="2" d="M0 7V-1M0 7-11 13M0 7 11 13"/><circle class="f" cx="0" cy="7" r="3.4"/><circle class="f" cx="-11" cy="13" r="2.8"/><circle class="f" cx="11" cy="13" r="2.8"/><circle class="f" cx="0" cy="-1" r="2.8"/><path stroke-width="2.4" d="M-11 8C-11-14 11-14 11 2.5"/><path class="f" transform="translate(11 5.5) rotate(90) scale(1.3)" d="M0 0-5.5 2.8-4.5 0-5.5-2.8Z"/></g>',
        tasks: {
            mechanistic_prediction: 'Electron-pushing mechanisms',
            ts_geometry: 'Transition-state geometry',
            reaction_network_modeling: 'Elementary networks',
        },
    },
    physics: {
        name: 'Physics & kinetics', color: '#0D4F7B',
        icon: '<g transform="scale(1 -1)"><path stroke-width="1.7" d="M-16-15V13H17"/><path stroke-width="2.6" d="M-13 5H-10C-7 5-7-8-4-8S-2 1 1 1 3-6 6-6 8 8 11 8H15"/></g>',
        tasks: {
            activation_barrier: 'Activation barriers',
            reaction_energetics: 'Reaction thermochemistry',
            reaction_rates: 'Reaction rates',
            reactive_potential: 'Reactive energies & forces',
            kinetic_parameter_inference: 'Kinetic parameter inference',
        },
    },
    transformations: {
        name: 'Single-step transformations', color: '#026CA9',
        icon: '<path stroke-width="2.2" d="M15.00 5.60 10.15 2.80 10.15 -2.80 15.00 -5.60 19.85 -2.80 19.85 2.80Z"/><path stroke-width="3" d="M15 5.6V12"/><circle class="f" cx="15" cy="13.4" r="2.3"/><path stroke-width="2" d="M-12.00 12.90 -15.38 10.95 -15.38 7.05 -12.00 5.10 -8.62 7.05 -8.62 10.95Z"/><path stroke-width="2" d="M-12.00 -5.10 -15.38 -7.05 -15.38 -10.95 -12.00 -12.90 -8.62 -10.95 -8.62 -7.05Z"/><path stroke-width="2" d="M-5.5 9H-1.5C2 9 3 0 7 0M-5.5-9H-1.5C2-9 3 0 7 0"/><path class="f" transform="translate(9.4 0) rotate(0) scale(1.15)" d="M0 0-5.5 2.8-4.5 0-5.5-2.8Z"/>',
        tasks: {
            forward_prediction: 'Forward products',
            retrosynthesis: 'Single-step precursors',
            reaction_center: 'Reaction centers',
        },
    },
    representation: {
        name: 'Representation & search', color: '#00829B',
        icon: '<path stroke-width="1.3" d="M-16 7.500H16M-8 0H8M-16-7.500H16" stroke-dasharray="2 2"/><path stroke-width="2.2" d="M-16 7.500-8 0-16-7.500M8 0 16 7.500V-7.500Z"/><circle class="f" cx="-16" cy="7.5" r="3"/><circle class="f" cx="-8" cy="0" r="3"/><circle class="f" cx="-16" cy="-7.5" r="3"/><circle class="f" cx="16" cy="7.5" r="3"/><circle class="f" cx="8" cy="0" r="3"/><circle class="f" cx="16" cy="-7.5" r="3"/>',
        tasks: {
            atom_mapping: 'Atom mapping',
            reaction_balancing: 'Completion & balancing',
            reaction_classification: 'Reaction classification',
            reaction_clustering: 'Reaction clustering',
            reaction_retrieval: 'Similarity & retrieval',
        },
    },
    selectivity: {
        name: 'Selectivity & mixtures', color: '#00967E',
        icon: '<path stroke-width="2.4" d="M-17 0H-4"/><path stroke-width="3.6" d="M-4 0C2 0 4 8.500 11 8.500"/><path stroke-width="1.7" d="M-4 0C2 0 4-8.500 12-8.500"/><path class="f" transform="translate(18 8.5) rotate(0) scale(1.7)" d="M0 0-5.500 2.800-4.500 0-5.500-2.800Z"/><path class="f" transform="translate(17 -8.5) rotate(0) scale(1.1)" d="M0 0-5.500 2.800-4.500 0-5.500-2.800Z"/>',
        tasks: {
            regioselectivity: 'Regioselectivity',
            enantioselectivity: 'Enantioselectivity',
            product_distribution: 'Product distributions',
            impurity_prediction: 'Side products & impurities',
        },
    },
    outcomes: {
        name: 'Outcomes & feasibility', color: '#309454',
        icon: '<path class="f" d="M-11.100-.500H11.100A11.500 11.500 0 1 0-11.100-.500Z"/><path stroke-width="2.2" d="M-3 16V7.600A11.500 11.500 0 1 1 3 7.600V16M-5 16H5"/>',
        tasks: {
            yield_conversion: 'Yield, response & conversion',
            reaction_success: 'Experimental success',
        },
    },
    conditions: {
        name: 'Conditions & procedures', color: '#80821F',
        icon: '<path stroke-width="2" d="M-5.500 3.500H5.500L0 13Z"/><path stroke-width="2.4" d="M-17-1.500H13"/><path class="f" transform="translate(18 -1.5) rotate(0) scale(1.35)" d="M0 0-5.500 2.800-4.500 0-5.500-2.800Z"/><path stroke-width="2" d="M-12-8.500H7"/>',
        tasks: {
            condition_recovery: 'Condition recovery',
            condition_ranking: 'Measured-condition ranking',
            sequential_optimization: 'Experiment selection',
            procedure_generation: 'Procedure generation',
        },
    },
    analysis: {
        name: 'Analysis & monitoring', color: '#B77300',
        icon: '<path stroke-width="1.7" d="M-17-13H17"/><path stroke-width="2.2" d="M-16-11.500H-11C-7.500-11.500-7.500 11.500-5.500 11.500S-3.500-11.500 0-11.500H2.500C6-11.500 6-.500 7.500-.500S9.500-11.500 13-11.500H16"/>',
        tasks: {
            analytical_interpretation: 'Mixture interpretation',
            reaction_progress_monitoring: 'Progress & endpoint monitoring',
        },
    },
    data: {
        name: 'Data acquisition & curation', color: '#C86700',
        icon: '<path stroke-width="2.2" d="M-10-15V15H4.500L10 9.500V-15Z"/><path stroke-width="1.7" d="M4.500 15V9.500H10M-6 7H1M-6 2H6M-6-10H6M-6-4H3"/><path class="f" transform="translate(7.5 -4) rotate(0) scale(0.9)" d="M0 0-5.500 2.800-4.500 0-5.500-2.800Z"/>',
        tasks: {
            literature_extraction: 'Literature extraction',
            reaction_record_curation: 'Record validation & correction',
        },
    },
    design: {
        name: 'Components & new reactivity', color: '#CF5C0D',
        icon: '<path stroke-width="2.2" d="M-5 5.49 -12.83 0.995 -12.83 -7.995 -5 -12.49 2.83 -7.995 2.83 0.995Z"/><path stroke-width="2" d="M2.800 1 8.500 6" stroke-dasharray="2.400 2"/><path stroke-width="2.8" d="M13.500 6V16M8.500 11H18.500"/>',
        tasks: {
            reaction_component_design: 'Conditioned component design',
            new_reactivity_discovery: 'New reactivity & scope',
        },
    },
    process: {
        name: 'Process engineering', color: '#AE534B',
        icon: '<path stroke-width="2.2" d="M-10.500 10V-5.500A10.500 10.500 0 0 1 10.500-5.500V10M-19 7H-10.500M10.500-4H18.500"/><path stroke-width="1.3" d="M-10.500 3.500H10.500"/><path stroke-width="2" d="M0 14V-8.500"/><path stroke-width="3" d="M-5.500-8.500H5.500"/><path class="f" d="M-3 13H3V18H-3Z"/>',
        tasks: {
            reactor_scale_modeling: 'Reactor & scale effects',
            process_control: 'Dynamic process control',
            process_impact_assessment: 'Resource & impact assessment',
        },
    },
    biocatalysis: {
        name: 'Biocatalysis & enzyme function', color: '#8E4A8A',
        icon: '<path class="f" d="M7 5.500C8.500 13.500-2 16-8.500 12.500-16.500 8.500-17.500-3.500-12.500-9.500-7-16 6.500-14.500 7-5.500L0 0ZM2.600 0 12.500 7.700V-7.700Z"/>',
        tasks: {
            enzyme_activity: 'Enzyme/assay activity',
            enzyme_retrieval: 'Enzyme-reaction retrieval',
            mutation_effects: 'Mutation effects',
            active_sites: 'Conditioned active sites',
            enzyme_kinetic_parameters: 'Enzyme kinetic parameters',
        },
    },
};
const familyStyle = (id) => `--f:${ATLAS[id]?.color || 'var(--accent)'}`;
const familyIcon = (id) => `<svg class="family-icon" viewBox="-20 -20 40 40" aria-hidden="true"><g transform="scale(1 -1)">${ATLAS[id]?.icon || ''}</g></svg>`;
const shortTask = (id) => ATLAS[catalog.tasks.get(id)?.family_id]?.tasks[id] || taskTitle(id);
const familyTitle = (id) => ATLAS[id]?.name || familyOf(id)?.title || id;
const score = (value) => {
    if (value === null || value === undefined) return '';
    return Math.abs(value) > 0 && Math.abs(value) < 0.001 ? value.toExponential(2) : String(parseFloat(value.toPrecision(4)));
};
const signed = (value) => `${value < 0 ? '\u2212' : '+'}${score(Math.abs(value))}`;

function submitUrl(item) {
    const template = {
        evaluation: item ? item.id : board.data.evaluations[0].id, method: 'Name of your method',
        score: 0, submitter: 'Your name', code: 'https://github.com/you/your-method',
        paper: 'https://doi.org/', date: new Date().toISOString().slice(0, 10),
    };
    return `${REPO}/new/main?filename=${encodeURIComponent('leaderboard/submissions/my-method.json')}`
        + `&value=${encodeURIComponent(JSON.stringify(template, null, 2))}`;
}

const groupUrl = (family) => `#/leaderboards/${path(family)}`;

/* The leaderboards follow the catalog: 12 families, their 40 tasks, then the tables of a task. */
const atlasOrder = (keys, id) => (keys.indexOf(id) + 1) || Infinity;
const sortedFamilies = () => [...catalog.summary.families].sort((a, b) =>
    atlasOrder(Object.keys(ATLAS), a.family_id) - atlasOrder(Object.keys(ATLAS), b.family_id));
const familyTasks = (family) => catalog.summary.tasks.filter((t) => t.family_id === family).sort((a, b) =>
    atlasOrder(Object.keys(ATLAS[family]?.tasks || {}), a.task_id) - atlasOrder(Object.keys(ATLAS[family]?.tasks || {}), b.task_id));
const taskBoards = (task) => board.data.evaluations.filter((item) => item.task === task);

/* Datasets of a task in catalog order, without tables that only repeat another one. */
const taskDatasets = (task) => (catalog.tasks.get(task)?.metadata?.bindings || []).filter((b) => b.role === 'primary')
    .map((b) => catalog.tables.find((t) => keyOf(t) === `${b.namespace}:${b.key}`)).filter(Boolean);

function fillBoardMenu() {
    $('#board-menu .menu-body', document).insertAdjacentHTML('beforeend', sortedFamilies().map(({ family_id: id }) =>
        `<a class="family" style="${familyStyle(id)}" href="${esc(groupUrl(id))}">${familyIcon(id)}${esc(familyTitle(id))}</a>`).join(''));
}

async function renderBoardFamily(family) {
    await loadBoard();
    const tasks = familyTasks(family);
    if (!tasks.length) throw new Error('No task family has this name.');
    document.title = `${familyTitle(family)} leaderboards · SynRXN`;
    main.innerHTML = `
        <div class="page">
            <div class="crumbs"><a href="#/leaderboards">Leaderboards</a> / <span>${esc(familyTitle(family))}</span></div>
            <h1 class="family family-title" style="${familyStyle(family)}">${familyIcon(family)}${esc(familyTitle(family))}</h1>
            <div class="scroll-x"><table class="list family-tasks">
                <thead><tr><th>Task</th><th>Dataset</th><th class="num">Leaderboards</th></tr></thead>
                <tbody>${tasks.map(({ task_id: task }) => {
                    const pages = boardPages(task);
                    const name = `<td class="name"><a href="${esc(boardUrl(task))}">${esc(shortTask(task))}</a></td>`;
                    if (!pages.length) return `<tr>${name}<td class="muted">No dataset</td><td class="num"><span class="muted">None yet</span></td></tr>`;
                    return pages.map((page, i) => `<tr${i ? ' class="more"' : ''}>${i ? '<td></td>' : name}
                        <td><a href="${esc(pageUrl(task, page))}">${esc(page.title)}</a></td>
                        <td class="num">${page.items.length || '<span class="muted">None yet</span>'}</td></tr>`).join('');
                }).join('')}</tbody></table></div>
        </div>`;
}

/* The metric without its subject, as the page names that already: "Barrier MAE" becomes "MAE". */
const SHORT_METRICS = { 'Reference map agreement': 'Agreement' };
const shortMetric = (item) => SHORT_METRICS[item.metric] || item.metric.match(/(?:MAE|MSE|RMSD)\b.*$/)?.[0] || item.metric;
const arrow = (item) => `<span class="arrow" title="${item.better === 'Higher' ? 'Higher' : 'Lower'} is better">${item.better === 'Higher' ? '\u2191' : '\u2193'}</span>`;
/* One number of decimals per table, enough to keep different scores apart. */
function decimals(values) {
    const most = Math.max(...values.map(Math.abs));
    const distinct = new Set(values).size;
    let places = most < 10 ? 3 : 2;
    if (values.some((v) => v && Math.abs(v) < 0.001)) places = 6;
    while (places < 6 && new Set(values.map((v) => v.toFixed(places))).size < distinct) places += 1;
    return places;
}

/* Columns follow TDC: rank, model, contact, link and the score. */
function boardTable(item, several) {
    const control = item.entries.find((entry) => entry.role === 'Control');
    const proposed = item.entries.find((entry) => entry.role === 'Proposed method');
    const places = decimals(item.entries.map((entry) => entry.score));
    const contact = (entry) => (entry.status === 'submitted' ? `${esc(entry.submitter)}${entry.date ? `, ${esc(entry.date)}` : ''}` : '\u2013');
    const results = `${REPO}/tree/main/baseline/result/${item.family}/${item.task}`;
    const links = (entry) => (entry.status === 'submitted'
        ? [entry.code && ['Code', entry.code], entry.paper && ['Paper', entry.paper]].filter(Boolean)
        : [['Results', results]]).map(([label, url]) => `<a href="${esc(url)}" target="_blank" rel="noopener">${label}</a>`).join(', ');
    const sizes = [item.items === null ? '' : plural(item.items, 'item'),
        item.groups !== null && item.groups !== item.items && item.group_unit ? `${num(item.groups)} groups (${item.group_unit})` : ''].filter(Boolean);
    const interval = item.gain.lower !== null && item.gain.upper !== null ? `, 95% interval ${score(item.gain.lower)} to ${score(item.gain.upper)}` : '';
    return `
    <section class="board" id="${esc(item.id.replace(/[^\w]+/g, '-'))}">
        <h2>${several ? esc(item.endpoint || item.metric) : 'Leaderboard'}</h2>
        <div class="scroll-x"><table class="list plain board-table">
            <thead><tr><th>Rank</th><th>Model</th><th>Contact</th><th>Link</th><th>${esc(shortMetric(item))} ${arrow(item)}</th></tr></thead>
            <tbody>${item.entries.map((entry) => `<tr><td>${entry.rank}</td><td>${esc(entry.method)}${entry.role === 'Control' ? ' <span class="muted">(control)</span>' : ''}</td>
                <td>${contact(entry)}</td><td>${links(entry)}</td><td class="score">${entry.score.toFixed(places).replace('-', '\u2212')}</td></tr>`).join('')}
            </tbody></table></div>
        <div class="board-foot"><details class="protocol"><summary>Protocol and notes</summary>
            <p><b>Evaluation ID.</b> <code>${esc(item.id)}</code></p>
            <p><b>Metric.</b> ${esc(metricLabel(item))}</p>
            ${item.split ? `<p><b>Split.</b> ${esc(item.split)}</p>` : ''}
            ${sizes.length ? `<p><b>Scored.</b> ${esc(sizes.join(', '))}</p>` : ''}
            ${control && proposed ? `<p><b>${esc(proposed.method)} minus control.</b> ${signed(proposed.score - control.score)}${interval}</p>` : ''}
            ${item.evidence ? `<p><b>Checked against.</b> ${esc(item.evidence)}</p>` : ''}
            ${item.notes ? `<p><b>Notes.</b> ${esc(item.notes)}</p>` : ''}
        </details>
        <a href="${esc(submitUrl(item))}" target="_blank" rel="noopener">Submit a result</a></div>
    </section>`;
}

/* Leaderboards on several catalog tables: the Minot one uses tables 53 to 56 with the combined release split. */
const COMBINED = [{ title: 'Minot combined LC–MS screen', slug: 'minot_combined', covers: /^Minot borylation (AL\d|pre-AL)$/ },
    { title: 'EnzChemRED', slug: 'enzchemred', covers: /^EnzChemRED/ }];

/* The dataset pages of a task: { title, slug, tables, items }, where items are its leaderboards. */
function boardPages(task) {
    const items = taskBoards(task);
    const pages = [];
    for (const table of taskDatasets(task)) {
        const title = table.title || table.table_key;
        const shared = COMBINED.find((c) => c.covers.test(title) && items.some((item) => item.dataset === c.title));
        const slug = shared ? shared.slug : table.table_key.split('/').pop();
        const page = pages.find((other) => other.slug === slug);
        if (page) page.tables.push(table);
        else pages.push({ title: shared ? shared.title : title, slug, tables: [table] });
    }
    for (const page of pages) page.items = items.filter((item) => item.dataset === page.title);
    return pages.sort((x, y) => (y.items.length > 0) - (x.items.length > 0) || x.title.localeCompare(y.title));
}
const pageUrl = (task, page) => `#/leaderboard/${path(task)}/${path(page.slug)}`;
/* A task with a single dataset opens that dataset. */
const boardUrl = (task) => {
    const pages = boardPages(task);
    return pages.length === 1 ? pageUrl(task, pages[0]) : `#/leaderboard/${path(task)}`;
};
const metricLabel = (item) => `${item.metric}${item.unit && item.unit !== 'index' ? ` (${item.unit})` : ''}`;
const metricLabels = (page) => [...new Set(page.items.map(metricLabel))];
const boardCrumbs = (entry, last) => `<div class="crumbs"><a href="#/leaderboards">Leaderboards</a> / <a href="${esc(groupUrl(entry.family_id))}">${esc(familyTitle(entry.family_id))}</a> / ${last}</div>`;

/* A task lists its datasets, each with its best result. */
async function renderLeaderboard(task) {
    await loadBoard();
    const entry = catalog.tasks.get(task);
    if (!entry) throw new Error('No task has this name.');
    const pages = boardPages(task);
    const best = ({ items }) => {
        if (!items.length) return '<span class="muted">None yet</span>';
        if (items.length > 1) return plural(items.length, 'leaderboard');
        const top = items[0].entries.filter((e) => e.rank === 1);
        return `${esc(top.map((e) => e.method).join(' and '))}, ${score(top[0].score)}`;
    };
    document.title = `${entry.title} leaderboards · SynRXN`;
    main.innerHTML = `
        <div class="page">
            ${boardCrumbs(entry, `<span>${esc(shortTask(entry.task_id))}</span>`)}
            <h1>${esc(shortTask(entry.task_id))}</h1>
            <p class="lede">Open a dataset to see its leaderboard.</p>
            <div class="scroll-x"><table class="list task-datasets">
                <thead><tr><th>Dataset</th><th class="num">Rows</th><th>Metric</th><th>Best result</th></tr></thead>
                <tbody>${pages.map((page) => `<tr><td class="name"><a href="${esc(pageUrl(task, page))}">${esc(page.title)}</a></td>
                    <td class="num">${num(page.tables.reduce((n, t) => n + t.stored_rows, 0))}</td>
                    <td>${esc(metricLabels(page).join(', '))}</td><td>${best(page)}</td></tr>`).join('')}</tbody></table></div>
        </div>`;
}

const SPLIT_ORDER = ['train', 'training', 'valid', 'val', 'validation', 'test'];
/* Style of a split, read from the protocol text of its leaderboards. */
const SPLIT_STYLES = [[/no local training/i, 'None (zero-shot)'], [/leave one .* out/i, 'Leave-one-group-out'], [/folds/i, 'Grouped 5-fold'],
    [/hash/i, 'Grouped hash'], [/curation split/i, 'Curated'], [/official|release|published/i, 'Released']];
function splitStyle(splits, evaluations) {
    const texts = [...new Set(evaluations.map((item) => item.split).filter(Boolean))];
    const styles = [...new Set(texts.map((text) => (SPLIT_STYLES.find(([pattern]) => pattern.test(text)) || [, text])[1]))];
    if (styles.length) return esc(styles.join(', '));
    return Object.keys(splits || {}).some((name) => !name.startsWith('none;')) ? 'Provided' : '<span class="muted">None</span>';
}

/* Sizes of the parts as train:valid:test, one line for each stored split column. */
function splitRatio(splits) {
    const groups = Object.entries(splits || {}).map(([name, counts]) => [name, Object.entries(counts).filter(([part]) => part !== '(unassigned)')])
        .filter(([, parts]) => parts.length && parts.length <= 6);
    if (!groups.length) return '<span class="muted">\u2013</span>';
    return groups.map(([name, parts]) => {
        parts.sort((x, y) => SPLIT_ORDER.indexOf(x[0]) - SPLIT_ORDER.indexOf(y[0]));
        return `<div>${groups.length > 1 ? `<span class="muted">${esc(name.replaceAll('_', ' '))}:</span> ` : ''}${esc(parts.map(([, n]) => num(n)).join(':'))}</div>`;
    }).join('');
}

const REVIEW_NOTES = {
    validation_new_literature_michael: 'The source review excluded this workbook because 42 of 109 measurements could not be confirmed.',
    validation_virtual_chemist: 'The source review excluded this workbook because 11 of 39 rows differ from published evidence and training independence remains unverified.',
    hitea_chiral_resolution: 'The two screens use different sign conventions. The available diagnostic measures absolute ee within each screen.',
};

/* One dataset of a task, laid out like a TDC leaderboard page. */
async function renderBoardDataset(task, slug, token) {
    await loadBoard();
    const entry = catalog.tasks.get(task);
    const pages = entry ? boardPages(task) : [];
    const page = pages.find((other) => other.slug === slug);
    if (!page) throw new Error('No leaderboard page has this name.');
    const details = await Promise.all(page.tables.map((t) => api('table', { namespace: t.namespace, table_key: t.table_key })));
    if (token !== routeToken) return;
    const list = (values) => esc([...new Set(values)].join(', ')) || '<span class="muted">None yet</span>';
    const single = pages.length === 1;
    document.title = `${page.title} leaderboard · SynRXN`;
    main.innerHTML = `
        <div class="page board-page">
            ${boardCrumbs(entry, single ? `<span>${esc(shortTask(entry.task_id))}</span>` : `<a href="${esc(boardUrl(task))}">${esc(shortTask(entry.task_id))}</a> / <span>${esc(page.title)}</span>`)}
            <div class="${single ? '' : 'board-layout'}">
                ${single ? '' : `<nav class="board-nav" aria-label="Datasets of this task"><h2>${esc(shortTask(entry.task_id))}</h2>
                    ${pages.map((other) => `<a href="${esc(pageUrl(task, other))}" ${other === page ? 'aria-current="page"' : ''}>${esc(other.title)}</a>`).join('')}</nav>`}
                <div class="board-main">
                    <h1 class="family family-title" style="${familyStyle(entry.family_id)}">${familyIcon(entry.family_id)}${esc(page.title)}</h1>
                    <div class="scroll-x"><table class="list plain">
                        <thead><tr><th>Dataset</th><th>Unit</th><th>Size</th><th>Task</th><th>Metric</th><th>Dataset split</th><th>Split ratio</th></tr></thead>
                        <tbody>${page.tables.map((t, i) => `<tr><td><a href="${esc(tableUrl(t))}">${esc(t.title || t.table_key)}</a></td>
                            <td>${list(page.items.map((item) => item.unit).filter(Boolean))}</td><td>${num(t.stored_rows)}</td><td>${esc(shortTask(task))}</td>
                            <td>${list(page.items.map(shortMetric))}</td><td>${splitStyle(details[i].splits, page.items)}</td><td class="num">${splitRatio(details[i].splits)}</td></tr>`).join('')}</tbody></table></div>
                    ${page.items.length ? page.items.map((item) => boardTable(item, page.items.length > 1)).join('')
                        : `<section class="board"><h2>Leaderboard</h2><p>${esc(REVIEW_NOTES[page.slug] || 'No results yet. Submissions open once this dataset has reference results.')}</p></section>`}
                </div>
            </div>
        </div>`;
}

const SUBMISSION_FIELDS = [
    ['evaluation', 'Yes', 'The evaluation ID, listed under <i>Protocol and notes</i> of each leaderboard, such as <code>7-condition_recovery/Condition micro F1</code>. The link under each table fills it in for you.'],
    ['method', 'Yes', 'The name of your method. It must differ from the methods already listed.'],
    ['score', 'Yes', 'Your score, in the unit and with the metric of that leaderboard.'],
    ['submitter', 'Yes', 'Your name or your group.'],
    ['code', 'Yes', 'An https link to the code or the release that produced the score.'],
    ['paper', 'No', 'An https link to a paper or preprint.'],
    ['date', 'No', 'The day you scored the method, as 2027-01-31. The build date is used if you leave it out.'],
    ['notes', 'No', 'Anything a reader needs, such as the training data.'],
];

/* Run against the 1.5.0 database: the result equals the control on the RDB7 leaderboard. */
const GUIDE_LOAD = `from synrxn import open_database

with open_database("synrxn.duckdb") as db:
    panel = dict(task="activation_barrier", panel="rdb7", split_scheme="source")
    train = db.examples(**panel, split="train").to_pandas()
    valid = db.examples(**panel, split="val").to_pandas()
    test = db.examples(**panel, split="test").to_pandas()

# Replace this line with your model, fitted on train and tuned on valid.
predictions = [train["ea"].astype(float).median()] * len(test)`;
const GUIDE_SCORE = `from synrxn.metrics import evaluate_task

result = evaluate_task(
    "activation_barrier",
    test["ea"].astype(float).tolist(),
    predictions,
    unit="kcal/mol",
)
print(result["reported_metrics"]["mae"])  # 24.489`;

/* Sections of the guidelines page, opened by #/leaderboards/<id>. */
const GUIDE_SECTIONS = [['load', 'Load the data and train'], ['score', 'Score the test set'], ['submit', 'Submit the result'], ['fields', 'Submission fields']];

async function renderGuidelines() {
    await loadBoard();
    const example = board.data.evaluations.find((item) => item.id === '86-activation_barrier/ea') || board.data.evaluations[0];
    const template = JSON.stringify({
        evaluation: example.id, method: 'Name of your method', score: 0, submitter: 'Your name',
        code: 'https://github.com/you/your-method', paper: 'https://doi.org/', date: '2027-01-31',
    }, null, 2);
    document.title = 'Leaderboard guidelines · SynRXN';
    main.innerHTML = `
        <div class="page"><div class="board-layout guide-layout">
            <nav class="board-nav guide-nav" aria-label="Contents">
                <h2>Guidelines</h2>
                ${GUIDE_SECTIONS.map(([id, title]) => `<a href="#/leaderboards/${id}">${title}</a>`).join('')}
                <div class="guide-families"><h2>Task families</h2>
                ${sortedFamilies().map(({ family_id: id }) => `<a href="${esc(groupUrl(id))}">${esc(familyTitle(id))}</a>`).join('')}</div>
            </nav>
            <div class="board-main submit-page">
            <h1>Leaderboard guidelines</h1>
            <p class="lede">Each leaderboard ranks methods on the same test examples of one dataset, next to a control. To add your own method, follow these three steps.</p>
            <h2 id="load">Step 1: Load the data and train</h2>
            <p>This example uses the RDB7 activation energies. Fit and select your model on training and validation data only.</p>
            <pre class="code-block">${esc(GUIDE_LOAD)}</pre>
            <p>The split differs between leaderboards, and some also remove training records that overlap the test set. Read <i>Protocol and notes</i> under the table before you train. <a href="#/panels">Evaluation panels</a> lists the panel and split names.</p>

            <h2 id="score">Step 2: Score the test set</h2>
            <pre class="code-block">${esc(GUIDE_SCORE)}</pre>
            <p>The training median gives the control score on the <a href="#/leaderboard/activation_barrier/rdb7">RDB7 leaderboard</a>. Report the metric and unit named on the leaderboard you submit to.</p>

            <h2 id="submit">Step 3: Submit the result</h2>
            <p>Save the result as <code>leaderboard/submissions/my-method.json</code> and open a pull request. The link under each leaderboard opens GitHub with this file started for you.</p>
            <div class="template-head"><span><button type="button" class="control" id="copy-template">Copy</button>
                <a class="control primary" href="${esc(submitUrl(example))}" target="_blank" rel="noopener">Open on GitHub</a></span></div>
            <pre class="code-block">${esc(template)}</pre>
            <h2 id="fields">Submission fields</h2>
            <div class="scroll-x"><table class="list"><thead><tr><th>Field</th><th>Required</th><th>Meaning</th></tr></thead>
                <tbody>${SUBMISSION_FIELDS.map(([name, required, text]) => `<tr><td class="name mono">${name}</td><td>${required}</td><td>${text}</td></tr>`).join('')}</tbody></table></div>
            <p>A workflow checks the file on the pull request. You can run the same check with <code>python synrxn/access/leaderboard.py validate</code>. After a maintainer merges the file, the leaderboard is rebuilt with your result. The workflow does not recompute your score, so the result is marked as submitted until a maintainer reruns it.</p>
        </div></div></div>`;
    $('#copy-template').addEventListener('click', async (event) => {
        try { await navigator.clipboard.writeText(template); event.target.textContent = 'Copied'; } catch (_) { event.target.textContent = 'Copy unavailable'; }
        setTimeout(() => { event.target.textContent = 'Copy'; }, 1800);
    });
}

/* ---------- API reference ---------- */

const API_GROUPS = [['catalog', 'Catalog'], ['records', 'Dataset rows'], ['panels', 'Evaluation panels'], ['chemistry', 'Drawing'], ['operations', 'Service']];
const API_PYTHON = (origin) => `import requests

page = requests.get(
    "${origin}/api/v1/panel/rows",
    params={"task": "activation_barrier", "panel": "rdb7",
            "split_scheme": "source", "split": "test", "limit": 3},
).json()
print(page["matched_rows"])  # rows in the test split
print(page["rows"][0])`;
const RESPONSE_LIMIT = 20000;

/* Built from /openapi.json, so it lists what the running service offers. */
async function renderApi(open, token) {
    const response = await fetch('/openapi.json');
    if (!response.ok) throw new Error('The API description did not load.');
    const { paths } = await response.json();
    if (token !== routeToken) return;
    const endpoints = Object.entries(paths).filter(([, methods]) => methods.get)
        .map(([url, { get }]) => ({ ...get, url, slug: url.replace(/^\/api\/v1\//, '').replace(/^\//, '') }));
    const input = (p) => {
        const schema = p.schema.anyOf?.find((s) => s.type !== 'null') || p.schema;
        const example = p.schema.examples?.[0] ?? '';
        const attributes = `name="${esc(p.name)}" aria-label="${esc(p.name)}" class="control"`;
        if (schema.type === 'boolean') {
            return `<select ${attributes}><option value="">${esc(p.schema.default)}</option><option>${!p.schema.default}</option></select>`;
        }
        return `<input ${attributes} ${schema.type === 'integer' ? 'type="number"' : 'type="text" spellcheck="false"'} value="${esc(example)}"
            placeholder="${esc(p.schema.default ?? (p.name === 'filter' ? 'column=value' : ''))}" ${p.required ? 'required' : ''}>`;
    };
    document.title = 'API · SynRXN';
    main.innerHTML = `
        <div class="page api-page">
            <h1>API</h1>
            <p class="lede">Read the datasets, panels and drawings over HTTP. Every endpoint is a GET request without a login. Responses are JSON, except the drawings.</p>
            <pre class="code-block">${esc(API_PYTHON(location.origin))}</pre>
            <p>Open an endpoint to see its parameters and try it on this database. To work with whole datasets, use the <a href="/docs/query_and_service.html">Python library</a>. The definition is also available as <a href="/openapi.json">OpenAPI JSON</a> and in <a href="/api/swagger">Swagger</a>.</p>
            ${API_GROUPS.map(([tag, title]) => `<h2>${title}</h2>${endpoints.filter((e) => e.tags?.includes(tag)).map((e) => `
                <details class="endpoint" data-slug="${esc(e.slug)}" ${e.slug === open ? 'open' : ''}>
                    <summary><code>${esc(e.url)}</code><span>${esc(e.summary)}</span></summary>
                    <form data-url="${esc(e.url)}">
                        <p>${esc(e.description)}</p>
                        ${e.parameters?.length ? `<table class="list"><thead><tr><th>Parameter</th><th>Value</th><th>Meaning</th></tr></thead>
                            <tbody>${e.parameters.map((p) => `<tr><td class="mono">${esc(p.name)}${p.required ? ' <span class="muted">required</span>' : ''}</td>
                            <td>${input(p)}</td><td>${esc(p.description)}</td></tr>`).join('')}</tbody></table>` : ''}
                        <div class="api-send"><button class="control">Send</button><a class="mono" target="_blank" rel="noopener"></a></div>
                        <div class="api-response" aria-live="polite"></div>
                    </form>
                </details>`).join('')}`).join('')}
        </div>`;
    main.querySelectorAll('.endpoint').forEach((details) => {
        const form = details.querySelector('form');
        const output = details.querySelector('.api-response');
        const link = details.querySelector('.api-send a');
        const address = () => {
            const query = new URLSearchParams([...new FormData(form)].filter(([, value]) => value !== ''));
            return form.dataset.url + (query.size ? `?${query}` : '');
        };
        const showAddress = () => { link.href = address(); link.textContent = address(); };
        showAddress();
        form.addEventListener('input', showAddress);
        details.addEventListener('toggle', () => {
            if (details.open && details.isConnected) history.replaceState(null, '', `#/api/${details.dataset.slug}`);
        });
        form.addEventListener('submit', async (event) => {
            event.preventDefault();
            output.textContent = 'Loading…';
            try {
                const reply = await fetch(address());
                const body = await reply.text();
                if (reply.headers.get('content-type')?.startsWith('image/svg')) {
                    output.innerHTML = `<img class="${new FormData(form).get('theme') === 'light' ? 'on-light' : 'on-dark'}" alt="Drawing of the SMILES" src="data:image/svg+xml,${encodeURIComponent(body)}">`;
                    return;
                }
                let shown = body;
                try { shown = JSON.stringify(JSON.parse(body), null, 2); } catch (_) { /* not JSON */ }
                const cut = shown.length > RESPONSE_LIMIT;
                output.innerHTML = `<p class="muted">${reply.ok ? '' : `Error ${reply.status}. `}${cut ? 'The start of the response. Open the address above for all of it.' : ''}</p>
                    <pre class="code-block">${esc(cut ? shown.slice(0, RESPONSE_LIMIT) : shown)}</pre>`;
            } catch (error) {
                output.textContent = `The request failed. ${error.message}`;
            }
        });
    });
    if (open) main.querySelector(`.endpoint[data-slug="${CSS.escape(open)}"]`)?.scrollIntoView();
}

/* ---------- Dataset and panel pages ---------- */

async function openDataset(kind, first, second, token) {
    const params = kind === 'table' ? { namespace: first, table_key: second } : { task: first, panel: second };
    const detail = await api(kind, params);
    if (token !== routeToken) return;
    const meta = detail[kind];
    view = {
        kind, params, detail, meta, q: '', filters: {}, scheme: '', split: '', sort: '', desc: false,
        limit: 50, offset: 0, page: null, selected: -1, hidden: new Set(), drawColumn: '', request: 0,
        structures: true,
    };
    try { view.structures = localStorage.getItem('synrxn_structures') !== '0'; } catch (_) {}
    const isTable = kind === 'table';
    const title = isTable ? meta.title || meta.table_key : `${taskTitle(meta.task)}: ${meta.panel}`;
    const source = meta.rights_json?.source_url || [meta.source_urls_json].flat()[0];
    const safeSource = /^https?:\/\//.test(source || '') ? source : '';
    document.title = `${title} · SynRXN`;
    main.innerHTML = `
        <div class="dataset">
            <div class="crumbs"><a href="${isTable ? '#/datasets' : '#/panels'}">${isTable ? 'Datasets' : 'Evaluation panels'}</a> / <span class="mono">${esc(isTable ? keyOf(meta) : `${meta.task}/${meta.panel}`)}</span></div>
            <h1>${esc(title)}</h1>
            <p class="facts">${[
                isTable && plural(meta.stored_rows, 'row'),
                plural(detail.schema.length, 'column'),
                isTable && esc(meta.effective_license_expression),
                safeSource && `<a href="${esc(safeSource)}" rel="noopener">${esc(safeSource.replace(/^https?:\/\/(www\.)?/, '').slice(0, 60))}</a>`,
            ].filter(Boolean).map((fact) => `<span>${fact}</span>`).join('')}</p>
            <div class="dataset-tasks">${[...new Set(isTable ? detail.bindings.map((b) => b.task_id) : [meta.task])].map((id) => `
                <a href="${esc(catalogUrl({ family: catalog.tasks.get(id)?.family_id, task: id }))}">${taskLabel(id)}</a>`).join('')}</div>
            <div class="tabs" role="tablist">
                ${[['records', 'Records'], ['about', 'About'], ['code', 'Use in code']].map(([id, label]) => `
                <button type="button" role="tab" id="tab-${id}" aria-controls="${id}" data-tab="${id}" aria-selected="${id === 'records'}">${label}</button>`).join('')}
            </div>
            <section id="records" class="records" role="tabpanel" aria-labelledby="tab-records">
                <div class="toolbar">
                    <input id="search" class="control" type="search" placeholder="Search records, then press Enter" aria-label="Search records">
                    ${splitControls()}
                    <details class="menu"><summary>Filter</summary><div class="menu-body"><form id="filter-form">
                        <select name="column" class="control" aria-label="Column">${detail.schema.map((c) => `<option>${esc(c.name)}</option>`).join('')}</select>
                        <input name="value" class="control" placeholder="Exact value" aria-label="Exact value" required>
                        <button class="control">Add filter</button></form></div></details>
                    <details class="menu"><summary>Columns</summary><div class="menu-body">${detail.schema.map((c) => `
                        <label><input type="checkbox" data-column="${esc(c.name)}" checked> ${esc(c.name)}</label>`).join('')}</div></details>
                    <details class="menu"><summary>Download</summary><div class="menu-body">
                        <button type="button" data-download="csv">Rows on this page (CSV)</button>
                        <button type="button" data-download="json">Rows on this page (JSON)</button></div></details>
                    <label hidden><input id="structures" type="checkbox" ${view.structures ? 'checked' : ''}> Show structures</label>
                </div>
                <div id="chips" class="chips" hidden></div>
                <div class="split">
                    <div id="grid" class="grid-wrap"><p class="message">Loading records…</p></div>
                    <aside id="record" class="record" aria-label="Selected record" hidden></aside>
                </div>
                <div class="pager"><span id="range" role="status"></span>
                    <label>Rows per page <select id="limit" class="control">${[25, 50, 100].map((n) => `<option ${n === view.limit ? 'selected' : ''}>${n}</option>`).join('')}</select></label>
                    <button type="button" class="control" data-page="-1" disabled>Previous</button>
                    <button type="button" class="control" data-page="1" disabled>Next</button></div>
            </section>
            <section id="about" class="prose" role="tabpanel" aria-labelledby="tab-about" hidden>${aboutHtml()}</section>
            <section id="code" class="prose" role="tabpanel" aria-labelledby="tab-code" hidden></section>
        </div>`;
    bindDataset();
    await loadRows();
}

function splitControls() {
    const { kind, detail } = view;
    const groups = Object.entries((kind === 'table' ? detail.splits : detail.scheme_counts) || {});
    return groups.map(([name, counts]) => {
        const parts = Object.entries(counts).filter(([part]) => part !== '(unassigned)');
        if (!parts.length) return '';
        const label = kind === 'table' ? name : `${name} split`;
        return `<select class="control" data-split="${esc(name)}" aria-label="${esc(label)}">
            <option value="">${esc(label.replaceAll('_', ' '))}: all</option>
            ${parts.map(([part, n]) => `<option value="${esc(part)}">${esc(part)} (${num(n)})</option>`).join('')}</select>`;
    }).join('');
}

function bindDataset() {
    const reload = () => { view.offset = 0; return loadRows(); };
    const runSearch = () => {
        const value = $('#search').value.trim();
        if (value !== view.q) { view.q = value; reload(); }
    };
    $('#search').addEventListener('keydown', (event) => { if (event.key === 'Enter') runSearch(); });
    $('#search').addEventListener('input', (event) => { if (!event.target.value) runSearch(); });
    $('#limit').addEventListener('change', (event) => { view.limit = Number(event.target.value); reload(); });
    $('#structures').addEventListener('change', (event) => {
        view.structures = event.target.checked;
        try { localStorage.setItem('synrxn_structures', view.structures ? '1' : '0'); } catch (_) {}
        renderGrid();
    });
    $('#filter-form').addEventListener('submit', (event) => {
        event.preventDefault();
        const form = event.target;
        view.filters[form.elements.column.value] = form.elements.value.value.trim();
        form.elements.value.value = '';
        form.closest('details').open = false;
        reload();
    });
    $('.toolbar').addEventListener('change', (event) => {
        const { split, column } = event.target.dataset;
        if (split !== undefined) {
            const { value } = event.target;
            if (view.kind === 'panel') { // the API applies one split scheme at a time
                view.scheme = value ? split : '';
                view.split = value;
                main.querySelectorAll('[data-split]').forEach((s) => { if (s !== event.target) s.value = ''; });
            } else if (value) view.filters[split] = value;
            else delete view.filters[split];
            reload();
        } else if (column !== undefined) {
            view.hidden[event.target.checked ? 'delete' : 'add'](column);
            renderGrid();
        }
    });
    $('.dataset').addEventListener('click', (event) => {
        const button = event.target.closest('button');
        if (!button) return;
        const { tab, page, download, unfilter, order, copy } = button.dataset;
        if (tab) showTab(tab);
        else if (page) { view.offset = Math.max(0, view.offset + Number(page) * view.limit); loadRows(); }
        else if (download) { downloadRows(download); button.closest('details').open = false; }
        else if (unfilter) { delete view.filters[unfilter]; reload(); }
        else if (order) {
            view.desc = view.sort === order && !view.desc;
            view.sort = order;
            reload();
        } else if (copy) copyCode(button, copy);
        else if (button.id === 'close-record') closeRecord();
    });
    $('#grid').addEventListener('click', (event) => {
        const row = event.target.closest('tr[data-row]');
        if (row) selectRecord(Number(row.dataset.row));
    });
    $('#grid').addEventListener('keydown', (event) => {
        const row = event.target.closest('tr[data-row]');
        if (!row) return;
        const step = { Enter: 0, ' ': 0, ArrowDown: 1, ArrowUp: -1 }[event.key];
        if (step === undefined) return;
        event.preventDefault();
        selectRecord(Number(row.dataset.row) + step);
    });
}

function showTab(tab) {
    for (const id of ['records', 'about', 'code']) {
        $(`#${id}`).hidden = id !== tab;
        $(`#tab-${id}`).setAttribute('aria-selected', String(id === tab));
    }
    if (tab === 'code') renderCode();
}

const filterParams = () => Object.entries(view.filters).map(([column, value]) => `${column}=${value}`);
const rowParams = () => ({
    ...view.params, split_scheme: view.scheme, split: view.split, q: view.q, filter: filterParams(),
    order_by: view.sort, descending: view.desc || '', limit: view.limit, offset: view.offset || '',
});

async function loadRows() {
    const active = view;
    const request = ++active.request;
    renderChips();
    if (active.kind === 'table' && !active.meta.readable) {
        $('#grid').innerHTML = '<p class="message">This build lists the dataset but does not store its rows.</p>';
        return;
    }
    $('#grid').classList.add('busy');
    try {
        const page = await api(`${active.kind}/rows`, rowParams());
        if (active !== view || request !== active.request) return;
        active.page = page;
        closeRecord();
        renderGrid();
        $('#grid').scrollTop = 0;
        if (page.rows.length && matchMedia('(min-width: 1100px)').matches) selectRecord(0, false);
        const end = page.offset + page.rows.length;
        $('#range').textContent = page.matched_rows
            ? `${num(page.offset + 1)}–${num(end)} of ${num(page.matched_rows)}${page.matched_rows < page.total_rows ? ` matching rows (${num(page.total_rows)} in total)` : ' rows'}`
            : 'No matching rows';
        $('[data-page="-1"]').disabled = page.offset === 0;
        $('[data-page="1"]').disabled = end >= page.matched_rows;
    } catch (error) {
        if (active !== view || request !== active.request) return;
        active.page = null;
        closeRecord();
        $('#range').textContent = '';
        main.querySelectorAll('[data-page]').forEach((b) => { b.disabled = true; });
        $('#grid').innerHTML = `<p class="message error">Could not load records. ${esc(error.message)}</p>`;
    } finally {
        if (active === view && request === active.request) $('#grid').classList.remove('busy');
    }
}

function renderChips() {
    const entries = Object.entries(view.filters);
    $('#chips').hidden = !entries.length;
    $('#chips').innerHTML = entries.map(([column, value]) => `
        <button type="button" data-unfilter="${esc(column)}" aria-label="Remove filter ${esc(column)}">${esc(column)} = ${esc(value)} ×</button>`).join('');
    if (view.kind === 'table') main.querySelectorAll('[data-split]').forEach((s) => { s.value = view.filters[s.dataset.split] || ''; });
}

const isReaction = (value) => typeof value === 'string' && /^[^\s>]+>[^\s>]*>[^\s>]+$/.test(value.trim());
const withoutMaps = (smiles) => smiles.replace(/:\d+\]/g, ']');

/* The server recognises structure columns by name; reactions under other names are found by value. */
function structureColumns(page) {
    return new Set([...page.chem_columns,
        ...page.selected_columns.filter((c) => page.rows.some((row) => isReaction(row[c])))]);
}

/* SMILES held in the JSON columns of a record, as [field name, SMILES]. */
const nestedCache = new WeakMap();
function nestedSmiles(row) {
    if (nestedCache.has(row)) return nestedCache.get(row);
    const found = [];
    const components = { reactant: [], product: [] }; // Open Reaction Database messages
    const visit = (value, name) => {
        if (Array.isArray(value)) value.forEach((item) => visit(item, name));
        else if (value && typeof value === 'object') {
            const smiles = Array.isArray(value.identifiers) && value.identifiers.find((id) => id.type === 'SMILES')?.value;
            const role = String(value.reaction_role || '').toLowerCase();
            if (smiles && components[role] && !components[role].includes(smiles)) components[role].push(smiles);
            const product = value.products || value.intended_product_smiles;
            const reactant = value.reactants || value.reactant_smiles;
            if (typeof product === 'string' && typeof reactant === 'string') found.push(['reactants >> products', `${reactant}>>${product}`]);
            Object.entries(value).forEach(([k, v]) => visit(v, k));
        } else if (typeof value === 'string' && value && /smiles/i.test(name)) found.push([name, value]);
    };
    for (const [column, value] of Object.entries(row)) {
        if (/^(inputs_json|context_json|payload)$/.test(column) && !isEmpty(value)) visit(parseJson(value), '');
    }
    if (components.reactant.length) {
        const sides = [components.reactant, components.product].map((side) => side.join('.'));
        found.push(sides[1] ? ['reactants >> products', sides.join('>>')] : ['reactants', sides[0]]);
    }
    const rank = ([name]) => (/product/i.test(name) ? 0 : /substrate|reactant/i.test(name) ? 1 : 2);
    const unique = found.filter(([name], n) => found.findIndex(([other]) => other === name) === n).sort((a, b) => rank(a) - rank(b));
    nestedCache.set(row, unique);
    return unique;
}

/* Structures of a record as [name, SMILES]: reactions first, unmapped before mapped. */
function drawable(row, chemColumns) {
    const found = [...chemColumns].filter((c) => !isEmpty(row[c])).map((c) => [c, text(row[c]).trim()]);
    if (!found.length && row.reactants && row.products) found.push(['reactants >> products', `${row.reactants}>>${row.products}`]);
    if (!found.length) found.push(...nestedSmiles(row));
    const rank = ([, smiles]) => (smiles.includes('>') ? 0 : 2) + (/:\d+\]/.test(smiles) ? 1 : 0);
    return found.sort((a, b) => rank(a) - rank(b));
}

function svgUrl(smiles, width, height) {
    const theme = document.documentElement.classList.contains('dark') ? 'dark' : 'light';
    return `/api/v1/render/svg?${new URLSearchParams({ smiles, theme, width, height })}`;
}

/* As in SynEPD, records are drawn by the public CDK Depict service, with the local RDKit as fallback. */
const CDK_DEPICT = 'https://www.simolecule.com/cdkdepict/depict';
const prefersLocal = () => { try { return localStorage.getItem('synrxn_depict') === 'rdkit'; } catch (_) { return false; } };
const setPrefersLocal = (local) => { try { localStorage.setItem('synrxn_depict', local ? 'rdkit' : 'cdk'); } catch (_) { /* storage off */ } };

function cdkUrl(smiles, abbr = 'off') {
    const style = document.documentElement.classList.contains('dark') ? 'cob' : 'cow';
    const annotate = /:\d+\]/.test(smiles) ? 'mapidx' : 'none';
    const plain = smiles.replace(/<-|->/g, '-'); // CDK cannot read the dative bonds that RDKit writes
    return `${CDK_DEPICT}/${style}/svg?${new URLSearchParams({ smi: plain, zoom: '1.5', abbr, hdisp: 'bridgehead', showtitle: 'false', annotate })}`;
}

function renderGrid() {
    const { page } = view;
    if (!page) return;
    const columns = page.selected_columns.filter((c) => !view.hidden.has(c));
    const chem = structureColumns(page);
    const numeric = new Set(columns.filter((c) => page.rows.some((r) => !isEmpty(r[c]))
        && page.rows.every((r) => isEmpty(r[c]) || (typeof r[c] !== 'object' && Number.isFinite(Number(r[c]))))));
    const canShow = page.rows.some((row) => drawable(row, chem).length);
    $('#structures').parentElement.hidden = !canShow;
    const structures = view.structures && canShow;
    const local = prefersLocal();
    if (!page.rows.length) {
        $('#grid').innerHTML = '<p class="message">No records match this search.</p>';
        return;
    }
    $('#grid').innerHTML = `<table class="grid"><thead><tr>${structures ? `<th class="structure" title="${local ? 'Drawn on this server' : 'Drawn by CDK Depict, an external service that receives the SMILES'}">Structure <small>${local ? 'RDKit' : 'CDK Depict'}</small></th>` : ''}${columns.map((c) => `
        <th class="${numeric.has(c) ? 'num' : ''}" ${view.sort === c ? `aria-sort="${view.desc ? 'descending' : 'ascending'}"` : ''}>
        <button type="button" data-order="${esc(c)}">${esc(c)}${view.sort === c ? (view.desc ? ' ↓' : ' ↑') : ''}</button></th>`).join('')}</tr></thead>
        <tbody>${page.rows.map((row, i) => {
            const drawing = structures && drawable(row, chem)[0];
            return `<tr data-row="${i}" tabindex="0" aria-selected="${i === view.selected}">
                ${structures ? `<td class="structure">${drawing ? thumbnail(withoutMaps(drawing[1]), local) : ''}</td>` : ''}
                ${columns.map((c) => (isEmpty(row[c]) ? '<td class="null">–</td>'
                    : `<td class="${numeric.has(c) ? 'num' : chem.has(c) ? 'smiles' : ''}">${esc(text(row[c]).slice(0, 200))}</td>`)).join('')}</tr>`;
        }).join('')}</tbody></table>`;
    $('#grid').querySelectorAll('.structure img.cdk').forEach((img) => img.addEventListener('error', () => {
        img.classList.remove('cdk');
        img.title = 'Drawn by local RDKit';
        img.src = img.dataset.local;
    }, { once: true }));
}

/* A key that is equal for the same molecule written in a different atom order. Where that is unsure, the text itself. */
function moleculeKey(smiles) {
    if (/[@/\\]/.test(smiles)) return smiles;
    const atoms = [], bonds = [], rings = {}, branches = [];
    let last = -1, bond = '';
    const connect = (a, b, type) => { bonds[a].push([b, type]); bonds[b].push([a, type]); };
    for (const [token] of smiles.matchAll(/\[[^\]]*\]|Br|Cl|%\d\d|<-|->|./g)) {
        if (token === '(') branches.push(last);
        else if (token === ')') last = branches.pop();
        else if (/^(%?\d+)$/.test(token)) {
            const ring = Number(token.replace('%', ''));
            if (rings[ring]) { connect(rings[ring][0], last, rings[ring][1] || bond); delete rings[ring]; } else rings[ring] = [last, bond];
            bond = '';
        } else if (/^[-=#:$~]$/.test(token)) bond = token === '-' ? '' : token;
        else if (/^(\[.*\]|[A-Za-z*]+)$/.test(token)) {
            atoms.push(token); bonds.push([]);
            if (last >= 0) connect(last, atoms.length - 1, bond);
            last = atoms.length - 1; bond = '';
        } else return smiles;
    }
    // Each round replaces an atom's number by the rank of its neighbourhood, described in text.
    let labels = atoms, key = '';
    for (let round = 0; round < Math.min(atoms.length, 12); round += 1) {
        const around = labels.map((label, n) => `${label}(${bonds[n].map(([m, type]) => type + labels[m]).sort()})`);
        const sorted = [...new Set(around)].sort();
        key += `|${[...around].sort()}`;
        labels = around.map((text) => String(sorted.indexOf(text)));
    }
    return key;
}

/* Enzyme steps repeat many residues on both sides of the arrow, which leaves no room for the ones that react. */
function withoutUnchanged(smiles) {
    const sides = smiles.split(/(?<!-)>/).map((side) => side.split('.').filter(Boolean));
    if (sides.length !== 3 || sides[0].length + sides[2].length <= 6) return { smiles, unchanged: 0 };
    const products = sides[2].map((molecule) => [moleculeKey(molecule), molecule]);
    const reactants = sides[0].filter((molecule) => {
        const n = products.findIndex(([key]) => key === moleculeKey(molecule));
        if (n >= 0) products.splice(n, 1);
        return n < 0;
    });
    if (!reactants.length || !products.length) return { smiles, unchanged: 0 };
    return { smiles: [reactants.join('.'), sides[1].join('.'), products.map(([, m]) => m).join('.')].join('>'), unchanged: sides[0].length - reactants.length };
}

function thumbnail(full, local) {
    const { smiles, unchanged } = withoutUnchanged(full);
    const own = esc(svgUrl(smiles, 440, 123));
    return `${local ? `<img loading="lazy" alt="" src="${own}">`
        : `<img class="cdk" loading="lazy" referrerpolicy="no-referrer" alt="" data-local="${own}" src="${esc(cdkUrl(smiles, 'on'))}">`}
        ${unchanged ? `<small>+ ${unchanged} unchanged</small>` : ''}`;
}

function selectRecord(index, focus = true) {
    const row = view.page?.rows[index];
    if (!row) return;
    view.selected = index;
    main.querySelectorAll('tr[data-row]').forEach((tr) => tr.setAttribute('aria-selected', String(Number(tr.dataset.row) === index)));
    if (focus) {
        const tr = $(`tr[data-row="${index}"]`);
        tr.focus({ preventScroll: true });
        tr.scrollIntoView({ block: 'nearest', inline: 'nearest' });
    }
    renderRecord(row);
}

function renderRecord(row) {
    const columns = view.page.selected_columns;
    const filled = columns.filter((c) => !isEmpty(row[c]));
    const empty = columns.filter((c) => isEmpty(row[c]));
    const chem = structureColumns(view.page);
    const drawings = drawable(row, chem);
    const drawing = drawings.find(([c]) => c === view.drawColumn) || drawings[0];
    const mapped = drawing && /:\d+\]/.test(drawing[1]);
    const smiles = drawing && (view.atomNumbers ? drawing[1] : withoutMaps(drawing[1]));
    const local = prefersLocal();
    const preview = drawing ? null : recordPreview([row], false);
    const pane = $('#record');
    pane.innerHTML = `
        <header><h2>Row ${num(view.page.offset + view.selected + 1)}</h2>
            <button type="button" id="close-record" class="text-btn">Close</button></header>
        ${drawing ? `<a class="drawing ${local ? '' : 'cdk'}" href="${esc(local ? svgUrl(smiles, 1200, 400) : cdkUrl(smiles))}" target="_blank" rel="noopener noreferrer" title="Open larger drawing">
            <img referrerpolicy="no-referrer" src="${esc(local ? svgUrl(smiles, 560, 200) : cdkUrl(smiles))}" alt="Structure drawn from ${esc(drawing[0])}"></a>
            <div class="drawing-options">${drawings.length > 1 ? `<select id="draw-column" class="control" aria-label="Structure to draw">${drawings.map(([c]) => `
                <option ${c === drawing[0] ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>` : `<span class="muted">${esc(drawing[0])}</span>`}
            ${mapped ? `<label><input id="atom-numbers" type="checkbox" ${view.atomNumbers ? 'checked' : ''}> Atom numbers</label>` : ''}
            <label><input id="local-depict" type="checkbox" ${local ? 'checked' : ''}> Use local RDKit</label></div>
            <p class="depict-note">${local ? 'Drawn on this server.' : 'Drawn by CDK Depict, an external service that receives this SMILES.'}</p>` : preview ? previewHtml(preview) : ''}
        <dl class="values">${filled.filter((c) => !chem.has(c)).map((c) => `<div><dt>${esc(c)}</dt><dd>${esc(text(row[c]))}</dd></div>`).join('')}</dl>
        <dl>${filled.filter((c) => chem.has(c)).map((c, i) => `<div class="smiles-field"><dt>${esc(c)}</dt>
            <button type="button" class="text-btn" data-copy="smiles-${i}">Copy</button><dd id="smiles-${i}">${esc(text(row[c]))}</dd></div>`).join('')}</dl>
        ${empty.length ? `<p class="muted">Empty: ${esc(empty.join(', '))}</p>` : ''}`;
    pane.hidden = false;
    pane.scrollTop = 0;
    $('#draw-column')?.addEventListener('change', (event) => {
        view.drawColumn = event.target.value;
        renderRecord(row);
        $('#draw-column').focus();
    });
    $('.drawing.cdk img', pane)?.addEventListener('error', (event) => {
        const link = event.target.parentElement;
        link.classList.remove('cdk');
        link.href = svgUrl(smiles, 1200, 400);
        event.target.src = svgUrl(smiles, 560, 200);
        $('.depict-note', pane).textContent = 'CDK Depict did not return a drawing, so this one is from local RDKit.';
    }, { once: true });
    $('#local-depict')?.addEventListener('change', (event) => {
        setPrefersLocal(event.target.checked);
        renderGrid();
        renderRecord(row);
        $('#local-depict').focus();
    });
    $('#atom-numbers')?.addEventListener('change', (event) => {
        view.atomNumbers = event.target.checked;
        renderRecord(row);
        $('#atom-numbers').focus();
    });
}

function closeRecord() {
    const row = $(`tr[data-row="${view.selected}"]`);
    row?.setAttribute('aria-selected', 'false');
    if ($('#record').contains(document.activeElement)) row?.focus({ preventScroll: true });
    view.selected = -1;
    $('#record').hidden = true;
}

function aboutHtml() {
    const { kind, meta, detail } = view;
    const isTable = kind === 'table';
    const rights = meta.rights_json || {};
    const list = (pairs) => `<dl class="meta">${pairs.filter(([, v]) => v).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}</dl>`;
    const fieldNames = (names) => (names || []).map((n) => `<code>${esc(n)}</code>`).join(', ');
    const tasks = (isTable ? detail.bindings : [{ task_id: meta.task, counting_unit: meta.counting_unit, fields: meta.task_fields }])
        .map((b) => {
            const fields = b.fields || b.binding_json?.task_fields?.[b.task_id] || {};
            const family = catalog.tasks.get(b.task_id)?.family_id || b.family_id || '';
            return `<div class="task"><h3><a href="${esc(catalogUrl({ family, task: b.task_id }))}">${esc(taskTitle(b.task_id))}</a></h3>
                ${list([['Inputs', fieldNames(fields.inputs)], ['Targets', fieldNames(fields.targets)], ['One row is', b.counting_unit !== 'source-table row' && esc(b.counting_unit)]])}</div>`;
        }).join('');
    const panels = isTable ? catalog.panels.filter((p) => (p.sources || []).some((s) => keyOf(s) === keyOf(meta))) : [];
    return `
        <h2>Tasks</h2>${tasks || '<p class="muted">No task uses this dataset.</p>'}
        ${panels.length ? `<h2>Evaluation panels</h2><p>${panels.map((p) => `<a href="${esc(panelUrl(p))}">${esc(taskTitle(p.task))}: ${esc(p.panel)}</a>`).join('<br>')}</p>` : ''}
        ${isTable ? `<h2>Source and license</h2>${list([
            ['License', esc(meta.effective_license_expression)],
            ['Obligations', (rights.license_obligations || []).map(esc).join('<br>')],
            ['Notes', esc(rights.qualification)],
            ['File', meta.source_path && `<code>${esc(meta.source_path)}</code>`],
            ['SHA-256', meta.sha256 && `<code>${esc(meta.sha256)}</code>`],
        ])}` : `<h2>Source datasets</h2><p>${(meta.sources || []).map((s) => `<a href="${esc(tableUrl(s))}">${esc(s.title || s.table_key)}</a>`).join('<br>')}</p>`}
        <h2>Columns</h2>
        <div class="scroll-x"><table class="list"><thead><tr><th>Name</th><th>Stored type</th></tr></thead>
        <tbody>${detail.schema.map((c) => `<tr><td class="mono">${esc(c.name)}</td><td>${esc(c.type)}</td></tr>`).join('')}</tbody></table></div>`;
}

function renderCode() {
    const { kind, meta, params } = view;
    const py = JSON.stringify;
    const args = [
        Object.keys(view.filters).length && `        filters=${py(view.filters)},\n`,
        view.sort && `        order_by=${py(view.sort)},\n        descending=${view.desc ? 'True' : 'False'},\n`,
        `        limit=${view.limit},\n`,
    ].filter(Boolean).join('');
    const selection = kind === 'table'
        ? `db.table(${py(params.namespace)}, ${py(params.table_key)})`
        : `db.examples(task=${py(params.task)}, panel=${py(params.panel)}${view.split ? `, split=${py(view.split)}, split_scheme=${py(view.scheme)}` : ''})`;
    const url = new URL(`/api/v1/${kind}/rows`, location.origin);
    for (const [key, value] of Object.entries(rowParams())) {
        for (const item of [value].flat()) if (!isEmpty(item)) url.searchParams.append(key, item);
    }
    const blocks = [
        ['Python', `from synrxn import open_database\n\nwith open_database("synrxn.duckdb") as db:\n    df = ${selection}.to_pandas(\n${args}    )`],
        kind === 'table' && meta.view_name && ['DuckDB SQL', `SELECT *\nFROM data."${meta.view_name}"\nLIMIT ${view.limit};`],
        ['HTTP', `curl '${url.toString().replaceAll("'", '%27')}'`],
    ].filter(Boolean);
    $('#code').innerHTML = `${blocks.map(([label, code], i) => `
        <div class="code-head"><h2>${label}</h2><button type="button" class="text-btn" data-copy="snippet-${i}">Copy</button></div>
        <pre id="snippet-${i}">${esc(code)}</pre>`).join('')}
        <p class="muted">Python and HTTP follow the column filters, split and sort order set under Records.${view.q ? ' Text search applies to HTTP only.' : ''}${
            view.detail.schema.some((c) => c.name === view.sort && c.type === 'VARCHAR') ? ' This column is stored as text, so Python sorts it alphabetically; convert it to a number first if needed.' : ''}</p>`;
}

async function copyCode(button, id) {
    try {
        await navigator.clipboard.writeText(document.getElementById(id).textContent);
        button.textContent = 'Copied';
    } catch (_) {
        getSelection().selectAllChildren(document.getElementById(id));
        button.textContent = 'Press Ctrl+C';
    }
    setTimeout(() => { button.textContent = 'Copy'; }, 1500);
}

function downloadRows(format) {
    const { page } = view;
    if (!page?.rows.length) return;
    const cell = (value) => (/[",\r\n]/.test(text(value)) ? `"${text(value).replaceAll('"', '""')}"` : text(value));
    const columns = page.selected_columns;
    const content = format === 'json'
        ? JSON.stringify(page.rows, null, 2)
        : [columns.map(cell), ...page.rows.map((row) => columns.map((c) => cell(row[c])))].map((r) => r.join(',')).join('\n');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([content], { type: format === 'json' ? 'application/json' : 'text/csv;charset=utf-8' }));
    link.download = `${Object.values(view.params).join('_').replaceAll('/', '_')}_rows_${page.offset + 1}-${page.offset + page.rows.length}.${format}`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

/* ---------- Routing and start-up ---------- */

async function route() {
    const token = ++routeToken;
    document.querySelectorAll('details.menu[open]').forEach((menu) => { menu.open = false; });
    const [pathname, query = ''] = location.hash.replace(/^#\/?/, '').split('?');
    const [page, first, ...rest] = pathname.split('/').map(decodeURIComponent);
    const home = (page === '' || page === 'home') && !query;
    const section = page === 'panels' || page === 'panel' ? 'panels'
        : page === 'leaderboards' || page === 'leaderboard' ? 'leaderboards' : page === 'api' ? 'api' : home ? 'home' : 'datasets';
    document.querySelectorAll('[data-nav]').forEach((a) => a.toggleAttribute('aria-current', a.dataset.nav === section));
    view = null;
    document.title = page === 'panels' ? 'Evaluation panels · SynRXN' : page === 'leaderboards' ? 'Leaderboards · SynRXN' : 'SynRXN Explorer';
    try {
        if ((page === 'table' || page === 'panel') && rest.length) {
            await openDataset(page, first, rest.join('/'), token);
        } else if (page === 'panels') renderPanels();
        else if (page === 'leaderboards' && first && !GUIDE_SECTIONS.some(([id]) => id === first)) await renderBoardFamily(first);
        else if (page === 'leaderboards') await renderGuidelines();
        else if (page === 'leaderboard' && first && rest.length) await renderBoardDataset(first, rest.join('/'), token);
        else if (page === 'leaderboard' && first) await renderLeaderboard(first);
        else if (page === 'api') await renderApi([first, ...rest].filter(Boolean).join('/'), token);
        else if (home) await renderHome();
        else renderCatalogue(new URLSearchParams(query));
        if (token !== routeToken) return;
        if (page === 'leaderboards' && GUIDE_SECTIONS.some(([id]) => id === first)) $(`#${first}`).scrollIntoView();
        else if (page !== 'api' || !first) scrollTo(0, 0);
    } catch (error) {
        if (token === routeToken) main.innerHTML = `<p class="message error">${esc(error.message)} <a href="#/datasets">Back to datasets</a></p>`;
    }
}

const themeButton = document.getElementById('theme-btn');
function labelTheme() {
    const label = `Switch to ${document.documentElement.classList.contains('dark') ? 'light' : 'dark'} theme`;
    themeButton.title = label;
    themeButton.setAttribute('aria-label', label);
}
themeButton.addEventListener('click', () => {
    const dark = document.documentElement.classList.toggle('dark');
    try { localStorage.setItem('synrxn_theme', dark ? 'dark' : 'light'); } catch (_) {}
    labelTheme();
    if (!view) { // redraw the drawings of the opening page and the catalogue
        main.querySelectorAll('[data-sample]').forEach((cell) => sampleObserver.observe(cell));
        const specimen = $('#specimen');
        if (specimen?.dataset.smiles) drawSpecimen(specimen, specimen.dataset.smiles);
    }
    if (view?.page) { // structure drawings are themed by the server
        renderGrid();
        if (view.selected >= 0) renderRecord(view.page.rows[view.selected]);
    }
});
document.addEventListener('click', (event) => {
    document.querySelectorAll('details.menu[open]').forEach((menu) => { if (!menu.contains(event.target) || event.target.closest('.nav-menu .menu-body a')) menu.open = false; });
});
document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    const open = document.querySelector('details.menu[open]');
    if (open) { open.open = false; open.querySelector('summary').focus(); } else if (view?.selected >= 0) closeRecord();
});

/* Submissions become GitHub issues: this server is read-only. */
document.querySelectorAll('[data-submit]').forEach((link) => link.addEventListener('click', () => {
    const dataset = view ? Object.values(view.params).join(':') : '';
    const [title, body] = link.dataset.submit === 'dataset'
        ? ['Dataset suggestion: ', 'Dataset name:\nSource (DOI or URL):\nLicense:\nPrediction task:\nNumber of reactions or records:\n\nNotes:\n']
        : [`Data problem: ${dataset}`, `Dataset: ${dataset}\nRecord ID:\n\nWhat is wrong:\n\nWhat it should be, with a source if possible:\n`];
    link.href = `https://github.com/TieuLongPhan/SynRXN/issues/new?${new URLSearchParams({ title, body })}`;
    link.closest('details').open = false;
}));

async function checkStatus() {
    const badge = document.getElementById('status');
    let online = false;
    try { online = (await api('health')).status === 'ready'; } catch (_) { /* shown as offline */ }
    const label = online ? 'Online' : 'Offline';
    if (badge.textContent !== label) badge.textContent = label;
    badge.classList.toggle('offline', !online);
}

async function start() {
    checkStatus();
    setInterval(() => { if (!document.hidden) checkStatus(); }, 60000);
    labelTheme();
    try {
        const [summary, tables, panels] = await Promise.all([
            api('summary'), api('tables', { admitted: true, limit: 1000 }), api('panels'),
        ]);
        Object.assign(catalog, { summary, tables: tables.items, panels: panels.items });
        for (const task of summary.tasks) {
            catalog.tasks.set(task.task_id, task);
            for (const b of task.metadata?.bindings || []) {
                const key = `${b.namespace}:${b.key}`;
                catalog.tasksOf.set(key, [...(catalog.tasksOf.get(key) || []), task.task_id]);
            }
        }
        fillBoardMenu();
        document.getElementById('nav-docs').hidden = !summary.docs_available;
        addEventListener('hashchange', route);
        await route();
    } catch (error) {
        main.innerHTML = `<p class="message error">Could not reach the database. ${esc(error.message)}</p>`;
    }
}
start();
