(() => {
  'use strict';

  const embedded = document.getElementById('epidemic-data');
  const data = JSON.parse(embedded.textContent);
  const byId = (id) => document.getElementById(id);
  const numeric = (value) => typeof value === 'number' && Number.isFinite(value);
  const average = (rows, value) =>
    rows.length ? rows.reduce((sum, row) => sum + value(row), 0) / rows.length : NaN;
  const numberFormat = new Intl.NumberFormat('pl-PL', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const formatNumber = (value) => (numeric(value) ? numberFormat.format(value) : '—');
  const formatPercent = (value) =>
    numeric(value)
      ? `${new Intl.NumberFormat('pl-PL', { maximumFractionDigits: 1 }).format(value)}%`
      : '—';
  const dateLabel = (value) => (typeof value === 'string' ? value.slice(0, 10) : '—');
  const DAY = 24 * 60 * 60 * 1000;
  const modelNames = {
    auto: 'Auto',
    persistence: 'Ostatnia wartość',
    seasonal: 'Sezonowy',
    ridge: 'Ridge',
    hgb: 'HGB',
    lightgbm: 'LightGBM',
    sarima: 'SARIMA',
  };
  const modelColors = {
    auto: '#9b86ff',
    persistence: '#8393af',
    seasonal: '#aa83d6',
    ridge: '#e5a152',
    hgb: '#53e2d3',
    lightgbm: '#5d75df',
    sarima: '#da7f9d',
  };
  const modelName = (name) => modelNames[name] || name;
  const modelColor = (name) => modelColors[name] || '#8393af';
  const observations = Array.isArray(data.history) ? data.history : [];
  const benchmarkHistory = Array.isArray(data.benchmark_history) ? data.benchmark_history : [];
  const predictions = [
    ...(Array.isArray(data.predictions) ? data.predictions : []),
    ...(Array.isArray(data.auto) ? data.auto : []),
  ];
  const forecasts = Array.isArray(data.forecast) ? data.forecast : [];
  const modelForecasts = Array.isArray(data.model_forecasts) ? data.model_forecasts : [];
  const intervalReports = Array.isArray(data.intervals) ? data.intervals : [];
  const page = document.body.dataset.page || 'overview';
  document.querySelectorAll('.nav-link').forEach((link) => {
    const active =
      link.getAttribute('href') ===
      { overview: 'dashboard', trends: 'forecasts', models: 'models', uncertainty: 'uncertainty' }[
        page
      ] +
        '.html';
    link.classList.toggle('active', active);
    if (active) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  const titles = {
    overview: 'Sytuacja epidemiologiczna',
    trends: 'Prognozy przyszłych tygodni',
    models: 'Porównanie modeli',
    uncertainty: 'Niepewność prognoz',
    history: 'Test historyczny · prognoza a obserwacja',
  };
  byId('page-title').textContent = titles[page];
  let selectedWeeks = page === 'history' ? 'all' : '26';
  const errorWeights = {};
  let exportRows = [];
  let exportContext = {};

  function text(id, value) {
    const element = byId(id);
    if (element) element.textContent = value;
  }

  function fillOptions(id, values, preferred, labels = (value) => value) {
    const select = byId(id);
    select.replaceChildren();
    for (const value of values) {
      const option = document.createElement('option');
      option.value = String(value);
      option.textContent = labels(value);
      select.append(option);
    }
    if (values.map(String).includes(String(preferred))) select.value = String(preferred);
    select.addEventListener('change', render);
  }

  function selection() {
    return {
      disease: byId('disease').value,
      region: byId('region').value,
      model: byId('model').value,
      horizon: Number(byId('horizon').value),
    };
  }

  function renderRanking(rows, selectedModel) {
    const body = byId('ranking');
    body.replaceChildren();
    const ranking = [...new Set(rows.map((row) => row.model))]
      .map((name) => {
        const matched = rows.filter((row) => row.model === name);
        return {
          name,
          count: matched.length,
          error: average(matched, (row) => Math.abs(row.target - row.prediction)),
        };
      })
      .sort((a, b) => a.error - b.error || a.name.localeCompare(b.name));
    const largestError = Math.max(1, ...ranking.map((row) => row.error));

    for (const model of ranking) {
      const row = document.createElement('tr');
      if (model.name === selectedModel) row.classList.add('is-selected');
      const nameCell = document.createElement('td');
      const name = document.createElement('span');
      name.className = 'model-name';
      const dot = document.createElement('span');
      dot.className = 'model-dot';
      dot.style.backgroundColor = modelColor(model.name);
      dot.setAttribute('aria-hidden', 'true');
      name.append(dot, document.createTextNode(modelName(model.name)));
      nameCell.append(name);
      const errorCell = document.createElement('td');
      const value = document.createElement('span');
      value.className = 'ranking-value';
      value.textContent = formatNumber(model.error);
      const bar = document.createElement('span');
      bar.className = 'ranking-bar';
      bar.style.width = `${Math.max(2, (model.error / largestError) * 100)}%`;
      bar.style.backgroundColor = modelColor(model.name);
      bar.setAttribute('aria-hidden', 'true');
      errorCell.append(value, bar);
      const countCell = document.createElement('td');
      countCell.textContent = String(model.count);
      row.append(nameCell, errorCell, countCell);
      body.append(row);
    }
    if (!ranking.length) emptyTable(body, 3, 'Brak wspólnych obserwacji do porównania.');
  }

  function renderWeighted(rows) {
    const body = byId('weighted-ranking');
    if (!body) return;
    body.replaceChildren();
    const results = [...new Set(rows.map((row) => row.model))].map((model) => {
      const sample = rows.filter((row) => row.model === model);
      return {
        model,
        values: [
          average(sample, (row) => Math.abs(row.prediction - row.target)),
          Math.sqrt(average(sample, (row) => (row.prediction - row.target) ** 2)),
          Math.abs(average(sample, (row) => row.prediction - row.target)),
        ],
      };
    });
    const scales = [0, 1, 2].map((index) =>
      Math.max(0, ...results.map((row) => row.values[index])),
    );
    results.forEach((row) => {
      const weights = (errorWeights[row.model] ||= [0.5, 0.3, 0.2]);
      const tr = document.createElement('tr');
      const name = document.createElement('td');
      name.textContent = modelName(row.model);
      name.title = `MAE ${formatNumber(row.values[0])}; RMSE ${formatNumber(row.values[1])}; |bias| ${formatNumber(row.values[2])}`;
      const details = document.createElement('small');
      details.style.display = 'block';
      details.style.color = '#738097';
      details.textContent = `MAE ${formatNumber(row.values[0])} · RMSE ${formatNumber(row.values[1])} · |bias| ${formatNumber(row.values[2])}`;
      name.append(details);
      tr.append(name);
      weights.forEach((value, index) => {
        const td = document.createElement('td');
        const input = document.createElement('input');
        input.type = 'number';
        input.min = '0';
        input.max = '10';
        input.step = '.1';
        input.value = String(value);
        input.setAttribute(
          'aria-label',
          `Waga ${['MAE', 'RMSE', 'bias'][index]}: ${modelName(row.model)}`,
        );
        input.addEventListener('change', () => {
          weights[index] = Math.min(10, Math.max(0, Number(input.value) || 0));
          renderWeighted(rows);
        });
        td.append(input);
        tr.append(td);
      });
      const sum = weights.reduce((a, b) => a + b, 0);
      const score = sum
        ? row.values.reduce(
            (total, value, index) =>
              total + weights[index] * (scales[index] ? value / scales[index] : 0),
            0,
          ) / sum
        : NaN;
      const td = document.createElement('td');
      td.textContent = formatNumber(score);
      tr.append(td);
      body.append(tr);
    });
    if (!results.length) emptyTable(body, 5, 'Brak wspólnych obserwacji do oceny.');
  }

  function emptyTable(body, columns, message) {
    const row = document.createElement('tr');
    const cell = document.createElement('td');
    cell.colSpan = columns;
    cell.className = 'table-empty';
    cell.textContent = message;
    row.append(cell);
    body.append(row);
  }

  function renderIntervals(disease) {
    const body = byId('intervals');
    body.replaceChildren();
    const rows = intervalReports
      .filter((row) => row.disease === disease && row.activity === 'high')
      .sort(
        (a, b) =>
          a.model.localeCompare(b.model) || a.interval_strategy.localeCompare(b.interval_strategy),
      );
    for (const entry of rows) {
      const row = document.createElement('tr');
      const values = [
        modelName(entry.model),
        entry.interval_strategy === 'regime' ? 'Zależna od trendu' : 'Wspólna pula',
        formatPercent(numeric(entry.coverage90) ? entry.coverage90 * 100 : NaN),
        formatNumber(entry.mean_interval_width),
        formatNumber(entry.WIS90),
        numeric(entry.interval_samples) ? String(entry.interval_samples) : '—',
      ];
      for (const value of values) {
        const cell = document.createElement('td');
        cell.textContent = value;
        row.append(cell);
      }
      body.append(row);
    }
    if (!rows.length) emptyTable(body, 6, 'Brak oceny przedziałów dla tej choroby.');
  }

  function renderLatest(history, forecast) {
    const latest = history.at(-1);
    const preceding = history.at(-2);
    text('latest', latest ? dateLabel(latest.date) : 'Brak obserwacji');
    text('level', latest ? formatNumber(latest.incidence) : '—');
    const changeElement = byId('weekly-change');
    const consecutive =
      latest && preceding && Date.parse(latest.date) - Date.parse(preceding.date) === 7 * DAY;
    if (consecutive && numeric(preceding.incidence) && preceding.incidence > 0) {
      const change = ((latest.incidence - preceding.incidence) / preceding.incidence) * 100;
      text('weekly-change', `${change > 0 ? '+' : ''}${formatPercent(change)} tydzień do tygodnia`);
      if (changeElement)
        changeElement.dataset.trend = change > 0 ? 'rising' : change < 0 ? 'falling' : 'stable';
    } else {
      text('weekly-change', 'Brak porównania tydzień do tygodnia');
      if (changeElement) changeElement.dataset.trend = 'missing';
    }
    const valid = forecast.filter((row) => numeric(row.prediction));
    const peak = valid.reduce(
      (best, row) => (!best || row.prediction > best.prediction ? row : best),
      null,
    );
    text('forecast-peak', peak ? formatNumber(peak.prediction) : '—');
    text(
      'forecast-peak-date',
      peak
        ? `${dateLabel(peak.target_date)} · tydzień +${peak.horizon}`
        : 'Brak zapisanej prognozy',
    );
  }

  function renderProspective(current) {
    const rows = (data.prospective || []).filter(
      (row) =>
        row.disease === current.disease &&
        row.region === current.region &&
        row.model === current.model &&
        row.horizon === current.horizon &&
        numeric(row.target) &&
        numeric(row.prediction),
    );
    const mae = average(rows, (row) => Math.abs(row.prediction - row.target));
    const rmse = Math.sqrt(average(rows, (row) => (row.prediction - row.target) ** 2));
    const bias = average(rows, (row) => row.prediction - row.target);
    text(
      'prospective-score',
      rows.length
        ? `${modelName(current.model)} · +${current.horizon} tyg. · ${rows.length} ocenionych prognoz · MAE ${formatNumber(mae)} · RMSE ${formatNumber(rmse)} · bias ${formatNumber(bias)} /100 tys.`
        : 'Brak rozstrzygniętych prognoz dla tego wyboru. Po pojawieniu się nowych danych aktualizacja automatycznie przeliczy ocenę.',
    );
  }

  function render() {
    const current = selection();
    renderProspective(current);
    text(
      'metadata-selection',
      `${current.disease} · ${current.region} · ${modelName(current.model)} · horyzont ${current.horizon} tyg.`,
    );
    text('metadata-current', data.metadata?.data_cutoff || 'Brak metadanych');
    text('metadata-benchmark', data.metadata?.benchmark_cutoff || 'Brak raportu testowego');
    const matches = (row) => row.disease === current.disease && row.region === current.region;
    const history = observations
      .filter(
        (row) => matches(row) && numeric(row.incidence) && Number.isFinite(Date.parse(row.date)),
      )
      .sort((a, b) => a.date.localeCompare(b.date));
    const forecastSource =
      page === 'trends' && current.model !== 'auto'
        ? modelForecasts.filter((row) => row.model === current.model)
        : forecasts;
    const future = forecastSource
      .filter(
        (row) =>
          matches(row) &&
          row.target_date > row.origin &&
          (page !== 'trends' || row.horizon <= current.horizon),
      )
      .sort((a, b) => a.horizon - b.horizon);
    const scored = predictions.filter(
      (row) =>
        matches(row) &&
        row.horizon === current.horizon &&
        numeric(row.target) &&
        numeric(row.prediction),
    );
    const selected = scored.filter((row) => row.model === current.model);
    text('mae', formatNumber(average(selected, (row) => Math.abs(row.prediction - row.target))));
    const bias = average(selected, (row) => row.prediction - row.target);
    text('bias', `${numeric(bias) && bias > 0 ? '+' : ''}${formatNumber(bias)}`);
    const availableIntervals = selected.filter(
      (row) => numeric(row.lower90) && numeric(row.upper90),
    );
    const coverage = average(availableIntervals, (row) =>
      Number(row.target >= row.lower90 && row.target <= row.upper90),
    );
    text('coverage', formatPercent(numeric(coverage) ? coverage * 100 : NaN));
    text(
      'intervalCount',
      `${availableIntervals.length} przedziałów / ${selected.length} ocenionych celów`,
    );
    text(
      'forecast-intro',
      `Prognoza ${modelName(page === 'trends' ? current.model : 'auto')} · najwyższy poziom w oknie ${page === 'trends' ? current.horizon : 8} tyg.`,
    );
    text(
      'forecast-title',
      page === 'trends' ? `Prognoza do ${current.horizon} tygodni` : 'Horyzont prognozy',
    );
    const horizonTag = document.querySelector('.forecast-panel .panel-tag');
    if (horizonTag) horizonTag.textContent = `1–${page === 'trends' ? current.horizon : 8} tygodni`;
    renderLatest(history, future);
    renderRanking(scored, current.model);
    renderWeighted(scored);
    renderIntervals(current.disease);

    let chartHistory;
    let chartForecast;
    if (page === 'trends' || current.model === 'auto') {
      chartHistory = history;
      chartForecast = future;
      text(
        'chart-caption',
        'Aktualne dane i prognoza Auto na najbliższe tygodnie. Zacieniony obszar przedstawia dostępny przedział prognozy 90%.',
      );
    } else {
      chartHistory = benchmarkHistory
        .filter(
          (row) => matches(row) && numeric(row.incidence) && Number.isFinite(Date.parse(row.date)),
        )
        .sort((a, b) => a.date.localeCompare(b.date));
      chartForecast = selected;
      text(
        'chart-caption',
        `Historyczna wersja danych: obserwacje i prognozy testowe ${modelName(current.model)} na ${current.horizon} tyg. Pokazane błędy obliczono na tej samej wersji obserwacji.`,
      );
    }
    if (page === 'trends')
      text(
        'chart-caption',
        future.length
          ? `Prognoza ${modelName(current.model)} na 1–${current.horizon} tygodni po ostatniej obserwacji (${dateLabel(history.at(-1)?.date)}). To przyszłość względem danych źródłowych, które mogą być opóźnione.`
          : 'Brak przyszłych tygodni w zapisanej prognozie. Pobierz nowe dane i ponownie uruchom prognozowanie.',
      );
    if (selectedWeeks !== 'all' && chartHistory.length) {
      const cutoff = Date.parse(chartHistory.at(-1).date) - (Number(selectedWeeks) - 1) * 7 * DAY;
      chartHistory = chartHistory.filter((row) => Date.parse(row.date) >= cutoff);
      chartForecast = chartForecast.filter((row) => Date.parse(row.target_date) >= cutoff);
    }
    const comparisonNames =
      page === 'trends'
        ? [...document.querySelectorAll('#compare-model-options input:checked')]
            .map((input) => input.value)
            .filter((name) => name !== current.model)
        : [];
    const comparisonRows = [
      ...modelForecasts,
      ...forecasts.map((row) => ({ ...row, model: 'auto' })),
    ].filter(
      (row) =>
        comparisonNames.includes(row.model) &&
        matches(row) &&
        row.horizon <= current.horizon &&
        row.target_date > row.origin,
    );
    const legend = byId('comparison-legend');
    if (legend) {
      legend.replaceChildren();
      for (const name of comparisonNames) {
        const item = document.createElement('span');
        item.textContent = modelName(name);
        item.style.borderColor = modelColors[name] || '#ddd';
        legend.append(item);
      }
    }
    drawChart(chartHistory, chartForecast, comparisonRows);
    if (
      chartForecast.some(
        (row) =>
          numeric(row.upper90) &&
          row.upper90 >
            Math.max(
              1,
              ...chartHistory.map((item) => item.incidence),
              ...chartForecast.map((item) => item.prediction),
            ) *
              1.025,
      )
    ) {
      text(
        'chart-caption',
        byId('chart-caption').textContent +
          ' Oś dopasowano do krzywych. Część przedziału wykraczająca poza wykres nie jest widoczna — pełne granice sprawdzisz w podpowiedzi punktu lub w CSV.',
      );
    }
    text(
      'active-filters',
      `${current.disease} / ${current.region} / ${modelName(current.model)} / +${current.horizon} tyg.`,
    );
    text(
      'live-status',
      `Ocena historyczna: ${selected.length} prognoz modelu ${modelName(current.model)} dla ${current.disease}, ${current.region}, dokładnie +${current.horizon} tyg. Wykres przyszłości obejmuje tygodnie od 1 do wybranego horyzontu.`,
    );
    exportRows = (
      page === 'trends'
        ? [...future, ...comparisonRows]
        : current.model === 'auto'
          ? future
          : selected
    ).map((row) => ({
      ...row,
      unit: 'reported_cases_per_100k',
      snapshot: page === 'trends' || current.model === 'auto' ? 'current' : 'benchmark',
    }));
    exportContext = current;
    const exportButton = byId('export');
    if (exportButton) exportButton.disabled = !exportRows.length;
  }

  function drawChart(history, prediction, comparisons = []) {
    const svg = byId('chart');
    svg.replaceChildren();
    svg.onpointermove = null;
    svg.onpointerleave = null;
    const ns = 'http://www.w3.org/2000/svg';
    function make(tag, attributes = {}, content, parent = svg) {
      const element = document.createElementNS(ns, tag);
      for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
      if (content !== undefined) element.textContent = content;
      parent.append(element);
      return element;
    }
    make('title', {}, 'Obserwowana zapadalność i prognozy na 100 tys. mieszkańców');
    const valid = prediction
      .filter((row) => numeric(row.prediction) && Number.isFinite(Date.parse(row.target_date)))
      .sort((a, b) => a.target_date.localeCompare(b.target_date));
    if (!history.length && !valid.length) {
      make(
        'text',
        { x: 410, y: 160, 'text-anchor': 'middle', fill: '#8393af', 'font-size': 14 },
        'Brak danych dla wybranego widoku',
      );
      return;
    }
    const extra = comparisons.filter(
      (row) => numeric(row.prediction) && Number.isFinite(Date.parse(row.target_date)),
    );
    const dates = [
      ...history.map((row) => Date.parse(row.date)),
      ...valid.map((row) => Date.parse(row.target_date)),
      ...extra.map((row) => Date.parse(row.target_date)),
    ];
    const start = Math.min(...dates);
    const end = Math.max(start + 7 * DAY, ...dates);
    const largest = Math.max(
      1,
      ...history.map((row) => row.incidence),
      ...valid.map((row) => row.prediction),
      ...extra.map((row) => row.prediction),
    );
    // Mały margines i drobny krok: maksimum 1500 daje oś do około 1550, nie 2000.
    const magnitude = 10 ** Math.floor(Math.log10(largest));
    const step = magnitude / 20;
    const ceiling = Math.ceil((largest * 1.025) / step) * step;
    const left = 64;
    const right = 1070;
    const top = 29;
    const bottom = 400;
    const x = (date) => left + ((Date.parse(date) - start) / (end - start)) * (right - left);
    const y = (value) => bottom - (value / ceiling) * (bottom - top);
    const pointPath = (points) =>
      points.map((point, index) => `${index ? 'L' : 'M'}${point[0]},${point[1]}`).join(' ');
    const tickFormat = new Intl.NumberFormat('pl-PL', {
      maximumFractionDigits: 1,
      notation: ceiling >= 10000 ? 'compact' : 'standard',
    });
    for (let tick = 0; tick <= 4; tick += 1) {
      const value = (ceiling * tick) / 4;
      make('line', {
        x1: left,
        x2: right,
        y1: y(value),
        y2: y(value),
        stroke: '#302b48',
        'stroke-dasharray': tick ? '4 5' : '0',
      });
      make(
        'text',
        { x: left - 12, y: y(value) + 4, 'text-anchor': 'end', fill: '#aaa8c4', 'font-size': 11 },
        tickFormat.format(value),
      );
    }
    for (let index = 0; index <= 4; index += 1) {
      const timestamp = start + ((end - start) * index) / 4;
      const date = new Date(timestamp).toISOString();
      make(
        'text',
        {
          x: x(date),
          y: 438,
          'text-anchor': index === 0 ? 'start' : index === 4 ? 'end' : 'middle',
          fill: '#aaa8c4',
          'font-size': 11,
        },
        dateLabel(date),
      );
    }
    const band = valid.filter((row) => numeric(row.lower90) && numeric(row.upper90));
    if (band.length > 1) {
      const upper = band.map((row) => [x(row.target_date), y(Math.min(ceiling, row.upper90))]);
      const lower = band
        .slice()
        .reverse()
        .map((row) => [x(row.target_date), y(Math.max(0, Math.min(ceiling, row.lower90)))]);
      make('path', { d: `${pointPath([...upper, ...lower])} Z`, fill: '#7660da', opacity: 0.22 });
    }
    let observedPath = '';
    history.forEach((row, index) => {
      const previous = history[index - 1];
      const connects = previous && Date.parse(row.date) - Date.parse(previous.date) <= 7 * DAY;
      observedPath += `${connects ? 'L' : 'M'}${x(row.date)},${y(row.incidence)} `;
    });
    if (observedPath)
      make('path', {
        d: observedPath,
        fill: 'none',
        stroke: '#53e2d3',
        'stroke-width': 2.8,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
      });
    if (valid.length)
      make('path', {
        d: pointPath(valid.map((row) => [x(row.target_date), y(row.prediction)])),
        fill: 'none',
        stroke: '#9b86ff',
        'stroke-width': 2.8,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
        'stroke-dasharray': '7 5',
      });

    for (const name of new Set(extra.map((row) => row.model))) {
      const rows = extra.filter((row) => row.model === name).sort((a, b) => a.horizon - b.horizon);
      const path = make('path', {
        d: pointPath(rows.map((row) => [x(row.target_date), y(row.prediction)])),
        fill: 'none',
        stroke: modelColors[name] || '#ddd',
        'stroke-width': 2,
        'stroke-dasharray': '4 4',
        'data-model': name,
      });
      make('title', {}, modelName(name), path);
    }
    const points = [
      ...history.map((row) => ({
        date: row.date,
        value: row.incidence,
        kind: 'Obserwacja',
        color: '#53e2d3',
      })),
      ...extra.map((row) => ({
        date: row.target_date,
        value: row.prediction,
        kind: modelName(row.model),
        color: modelColors[row.model] || '#ddd',
      })),
      ...valid.map((row) => ({
        date: row.target_date,
        value: row.prediction,
        lower: row.lower90,
        upper: row.upper90,
        kind: 'Prognoza',
        color: '#9b86ff',
      })),
    ];
    const focusLine = make('line', {
      x1: 0,
      x2: 0,
      y1: top,
      y2: bottom,
      stroke: '#aab6cb',
      'stroke-dasharray': '3 4',
      visibility: 'hidden',
      'pointer-events': 'none',
    });
    const focusDot = make('circle', {
      r: 5,
      fill: '#fff',
      'stroke-width': 2.5,
      visibility: 'hidden',
      'pointer-events': 'none',
    });
    const tooltip = make('g', {
      visibility: 'hidden',
      'pointer-events': 'none',
      'aria-hidden': 'true',
    });
    make(
      'rect',
      { width: 230, height: 75, rx: 10, fill: '#182740', opacity: 0.97 },
      undefined,
      tooltip,
    );
    const tooltipDate = make(
      'text',
      { x: 13, y: 20, fill: '#b8c5dd', 'font-size': 11 },
      '',
      tooltip,
    );
    const tooltipValue = make(
      'text',
      { x: 13, y: 42, fill: '#fff', 'font-size': 13, 'font-weight': 600 },
      '',
      tooltip,
    );
    const tooltipRange = make(
      'text',
      { x: 13, y: 61, fill: '#b8c5dd', 'font-size': 10 },
      '',
      tooltip,
    );
    function hideTooltip() {
      tooltip.setAttribute('visibility', 'hidden');
      focusLine.setAttribute('visibility', 'hidden');
      focusDot.setAttribute('visibility', 'hidden');
    }
    function showTooltip(point) {
      const px = x(point.date);
      const py = y(point.value);
      focusLine.setAttribute('x1', px);
      focusLine.setAttribute('x2', px);
      focusLine.setAttribute('visibility', 'visible');
      focusDot.setAttribute('cx', px);
      focusDot.setAttribute('cy', py);
      focusDot.setAttribute('stroke', point.color);
      focusDot.setAttribute('visibility', 'visible');
      tooltip.setAttribute(
        'transform',
        `translate(${Math.min(right - 230, Math.max(left, px + 14))},${Math.max(top, Math.min(bottom - 78, py - 87))})`,
      );
      tooltipDate.textContent = dateLabel(point.date);
      tooltipValue.textContent = `${point.kind}: ${formatNumber(point.value)} /100 tys.`;
      tooltipRange.textContent =
        numeric(point.lower) && numeric(point.upper)
          ? `Przedział 90%: ${formatNumber(point.lower)} – ${formatNumber(point.upper)}`
          : 'Brak przedziału dla tego punktu';
      tooltip.setAttribute('visibility', 'visible');
    }
    for (const row of valid) {
      const point = points.find(
        (candidate) => candidate.kind === 'Prognoza' && candidate.date === row.target_date,
      );
      const dot = make('circle', {
        cx: x(row.target_date),
        cy: y(row.prediction),
        r: 3.8,
        fill: '#9b86ff',
        stroke: '#fff',
        'stroke-width': 1.8,
        tabindex: 0,
        role: 'img',
        'aria-label': `Prognoza ${dateLabel(row.target_date)}: ${formatNumber(row.prediction)} na 100 tysięcy`,
      });
      dot.addEventListener('focus', () => showTooltip(point));
      dot.addEventListener('blur', hideTooltip);
      dot.addEventListener('pointerenter', () => showTooltip(point));
    }
    for (const row of extra) {
      const point = {
        date: row.target_date,
        value: row.prediction,
        kind: modelName(row.model),
        color: modelColors[row.model] || '#ddd',
      };
      const dot = make('circle', {
        cx: x(row.target_date),
        cy: y(row.prediction),
        r: 3.5,
        fill: point.color,
        stroke: '#101020',
        'stroke-width': 1,
        tabindex: 0,
        role: 'img',
        'data-comparison-model': row.model,
        'aria-label': `${point.kind} ${dateLabel(row.target_date)}: ${formatNumber(row.prediction)} na 100 tysięcy`,
      });
      dot.addEventListener('focus', () => showTooltip(point));
      dot.addEventListener('blur', hideTooltip);
      dot.addEventListener('pointerenter', () => showTooltip(point));
    }
    // Tooltip stays above both series and the keyboard-focusable prediction dots.
    svg.append(tooltip);
    svg.onpointermove = (event) => {
      const matrix = svg.getScreenCTM();
      if (!matrix || !points.length) return;
      const coordinate = svg.createSVGPoint();
      coordinate.x = event.clientX;
      coordinate.y = event.clientY;
      const local = coordinate.matrixTransform(matrix.inverse());
      if (local.x < left || local.x > right || local.y < top || local.y > bottom) {
        hideTooltip();
        return;
      }
      const nearest = points.reduce((best, point) => {
        const distance =
          Math.abs(x(point.date) - local.x) + Math.abs(y(point.value) - local.y) * 0.15;
        return !best || distance < best.distance ? { point, distance } : best;
      }, null);
      showTooltip(nearest.point);
    };
    svg.onpointerleave = hideTooltip;
  }

  function csvField(value) {
    if (value === null || value === undefined || (typeof value === 'number' && !numeric(value)))
      return '';
    let valueText = String(value);
    if (typeof value === 'string' && /^\s*[=+\-@]|^[\t\r\n]/.test(valueText))
      valueText = `'${valueText}`;
    return `"${valueText.replaceAll('"', '""')}"`;
  }

  function exportCsv() {
    if (!exportRows.length) return;
    const columns = [
      'disease',
      'region',
      'model',
      'origin',
      'target_date',
      'horizon',
      'target',
      'prediction',
      'lower90',
      'upper90',
      'unit',
      'snapshot',
    ];
    const rows = exportRows.map((row) => ({ ...row, model: row.model || exportContext.model }));
    const csv =
      '\ufeff' +
      [
        columns.join(';'),
        ...rows.map((row) => columns.map((column) => csvField(row[column])).join(';')),
      ].join('\r\n');
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
    const anchor = document.createElement('a');
    anchor.href = url;
    const filename =
      `${exportContext.disease}_${exportContext.region}_${exportContext.model}`.replace(
        /[^\p{L}\p{N}_-]/gu,
        '_',
      );
    anchor.download = `prognozy_${filename}.csv`;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    text('live-status', `Wyeksportowano ${rows.length} wierszy CSV dla ${exportContext.region}.`);
  }

  function setupNavigation() {
    const toggle = byId('menu-toggle');
    const sidebar = byId('sidebar');
    if (!toggle || !sidebar) return;
    function close() {
      sidebar.classList.remove('is-open');
      document.body.classList.remove('nav-open');
      toggle.setAttribute('aria-expanded', 'false');
    }
    toggle.addEventListener('click', () => {
      const open = !sidebar.classList.contains('is-open');
      sidebar.classList.toggle('is-open', open);
      document.body.classList.toggle('nav-open', open);
      toggle.setAttribute('aria-expanded', String(open));
    });
    sidebar.querySelectorAll('a[href^="#"]').forEach((link) => {
      link.addEventListener('click', () => {
        sidebar.querySelectorAll('a').forEach((entry) => entry.removeAttribute('aria-current'));
        link.setAttribute('aria-current', 'location');
        close();
      });
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') close();
    });
    document.addEventListener('click', (event) => {
      if (!sidebar.contains(event.target) && !toggle.contains(event.target)) close();
    });
  }

  fillOptions('disease', ['Grypa', 'COVID-19', 'RSV'], 'Grypa');
  fillOptions(
    'region',
    [...new Set(observations.map((row) => row.region))].sort((a, b) => a.localeCompare(b, 'pl')),
    'ŁÓDZKIE',
  );
  fillOptions(
    'model',
    [
      'auto',
      ...new Set(
        (page === 'trends' ? modelForecasts : predictions)
          .filter((row) => row.model !== 'auto')
          .map((row) => row.model),
      ),
    ],
    page === 'history' ? 'hgb' : 'auto',
    modelName,
  );
  fillOptions(
    'horizon',
    [1, 2, 3, 4, 5, 6, 7, 8],
    page === 'trends' ? 8 : 1,
    (value) => `${value} ${value === 1 ? 'tydzień' : value < 5 ? 'tygodnie' : 'tygodni'}`,
  );
  const latestDate = observations.reduce(
    (latest, row) => (row.date > latest ? row.date : latest),
    '',
  );
  text('source-date', latestDate ? dateLabel(latestDate) : 'Brak danych');
  if (page === 'trends')
    document.querySelector('label[for="horizon"]').textContent = 'Horyzont prognozy (tygodnie)';
  const ageDays = Math.max(0, Math.floor((Date.now() - Date.parse(latestDate)) / DAY));
  const stale = ageDays > 14;
  text(
    'data-freshness',
    `Ostatni tydzień obserwacji: ${dateLabel(latestDate)} · ${ageDays} dni od początku tygodnia${stale ? ' · dane opóźnione' : ''}.`,
  );
  const freshnessPanel = document.querySelector('.freshness-panel');
  if (freshnessPanel) freshnessPanel.dataset.stale = String(stale);
  text(
    'forecast-freshness',
    `Prognozy przeliczone: ${dateLabel(data.metadata?.forecast_created)} · stan danych prognozy: ${dateLabel(data.metadata?.forecast_cutoff)}. Aktualizacja: python main.py dashboard --refresh-data.${data.metadata?.forecast_cutoff && dateLabel(data.metadata.forecast_cutoff) !== dateLabel(latestDate) ? ' Uwaga: prognoza pochodzi z innej wersji czasowej danych.' : ''}${data.metadata?.selection_source === 'persistence_until_validated_selection' ? ' Auto: ostatnia wartość do czasu wykonania walidacji modeli.' : ''}`,
  );
  const options = byId('compare-model-options');
  if (options)
    for (const name of ['auto', ...new Set(modelForecasts.map((row) => row.model))]) {
      const label = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.value = name;
      input.addEventListener('change', render);
      label.append(input, document.createTextNode(modelName(name)));
      options.append(label);
    }

  byId('export')?.addEventListener('click', exportCsv);
  document.querySelectorAll('.trend-range-options button').forEach((button) => {
    button.addEventListener('click', () => {
      selectedWeeks = button.dataset.weeks;
      document
        .querySelectorAll('.trend-range-options button')
        .forEach((option) => option.setAttribute('aria-pressed', String(option === button)));
      render();
    });
  });
  document
    .querySelectorAll('.trend-range-options button')
    .forEach((button) =>
      button.setAttribute('aria-pressed', String(button.dataset.weeks === selectedWeeks)),
    );
  setupNavigation();
  render();
})();
