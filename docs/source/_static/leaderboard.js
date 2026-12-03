/* EasyTPP leaderboard. Tabulator 6.3.1 is loaded separately under the MIT license. */
(() => {
  "use strict";

  const script = document.currentScript;
  const dataURL = new URL("leaderboard.json", script.src);
  const siteURL = new URL("../", dataURL);
  const number = new Intl.NumberFormat("en", { maximumSignificantDigits: 6 });

  function validate(data) {
    if (data.schema_version !== 1 || !["pending", "ready"].includes(data.status) ||
        typeof data.message !== "string" || !Array.isArray(data.results)) {
      throw new Error("Unsupported leaderboard schema.");
    }
    function catalog(entries, fields) {
      if (!Array.isArray(entries) || !entries.length) throw new Error("Missing catalog.");
      const ids = new Set();
      entries.forEach((entry) => {
        if (!fields.every((field) => typeof entry[field] === "string" && entry[field].trim()) ||
            ids.has(entry.id)) throw new Error("Invalid catalog entry.");
        ids.add(entry.id);
      });
      return ids;
    }
    const datasets = catalog(data.datasets, ["id", "label"]);
    const metrics = catalog(data.metrics, ["id", "label", "direction", "description"]);
    const models = catalog(data.models, ["id", "name", "doc"]);
    data.metrics.forEach((metric) => {
      if (!["higher", "lower"].includes(metric.direction)) throw new Error("Invalid direction.");
    });
    data.models.forEach((model) => {
      const url = new URL(model.doc, siteURL);
      if (url.origin !== siteURL.origin || !url.pathname.startsWith(siteURL.pathname) ||
          !url.pathname.endsWith(".html")) throw new Error("Invalid model link.");
    });
    const triples = new Set();
    data.results.forEach((row) => {
      const key = JSON.stringify([row.dataset, row.model, row.metric]);
      if (!datasets.has(row.dataset) || !metrics.has(row.metric) || !models.has(row.model) ||
          !Number.isFinite(row.mean) || !Number.isFinite(row.std) || row.std < 0 ||
          !Number.isInteger(row.n_seeds) || row.n_seeds < 1 ||
          !Number.isInteger(row.epochs) || row.epochs < 1 ||
          typeof row.easy_tpp_version !== "string" || !row.easy_tpp_version.trim() ||
          typeof row.config_hash !== "string" || !row.config_hash.trim() || triples.has(key)) {
        throw new Error("Invalid or duplicate result.");
      }
      if ((row.metric === "rmse" && row.mean < 0) ||
          (row.metric === "acc" && (row.mean < 0 || row.mean > 1))) {
        throw new Error("Metric value outside its domain.");
      }
      triples.add(key);
    });
    return data;
  }

  function rankedRows(data, dataset, metric) {
    const sign = metric.direction === "higher" ? -1 : 1;
    const rows = data.results.filter((row) => row.dataset === dataset && row.metric === metric.id)
      .map((row) => ({ ...row }))
      .sort((a, b) => sign * (a.mean - b.mean) || a.model.localeCompare(b.model));
    let rank = 0;
    rows.forEach((row, index) => {
      if (!index || row.mean !== rows[index - 1].mean) rank = index + 1;
      row.rank = rank;
    });
    return rows;
  }

  function init() {
    const root = document.getElementById("leaderboard");
    if (!root) return;
    const tabs = document.getElementById("dataset-tabs");
    const panel = document.getElementById("dataset-panel");
    const selector = document.getElementById("leaderboard-metric");
    const help = document.getElementById("metric-help");
    const description = document.getElementById("metric-description");
    const download = document.getElementById("download-csv");
    const state = document.getElementById("leaderboard-state");
    const message = document.getElementById("leaderboard-message");
    const detail = document.getElementById("leaderboard-detail");
    const tableElement = document.getElementById("leaderboard-table");
    let table = null;
    let selectedDataset;
    let payload;
    let tabButtons = [];

    function showState(text, explanation, error = false) {
      state.hidden = false;
      state.classList.toggle("is-error", error);
      state.querySelector(".state-eyebrow").textContent = error ? "Unable to load" : "Release leaderboard";
      message.textContent = text;
      detail.textContent = explanation;
      tableElement.hidden = true;
      download.disabled = true;
    }

    function render() {
      const metric = payload.metrics.find((item) => item.id === selector.value);
      description.textContent = metric.description + " " +
        (metric.direction === "higher" ? "Ranked highest first." : "Ranked lowest first.");
      help.title = metric.description;
      selector.title = metric.description;
      tabButtons.forEach((button) => {
        const selected = button.dataset.dataset === selectedDataset;
        button.setAttribute("aria-selected", String(selected));
        button.tabIndex = selected ? 0 : -1;
        if (selected) panel.setAttribute("aria-labelledby", button.id);
      });
      if (table) {
        table.destroy();
        table = null;
      }
      download.disabled = true;
      if (payload.status === "pending" || !payload.results.length) {
        showState(payload.message, "Explore the models and evaluation conventions while the release runs are prepared.");
        return;
      }
      const rows = rankedRows(payload, selectedDataset, metric);
      if (!rows.length) {
        showState("No released results for this selection.", "Choose another dataset or metric to explore available results.");
        return;
      }
      if (typeof window.Tabulator !== "function") {
        showState("The interactive table could not load.", "Reload the page to retry. The leaderboard JSON is also available through the data contract link.", true);
        return;
      }
      const modelMap = new Map(payload.models.map((model) => [model.id, model]));
      state.hidden = true;
      tableElement.hidden = false;
      const current = new window.Tabulator(tableElement, {
        data: rows,
        layout: "fitColumns",
        columnDefaults: { headerSort: false, resizable: false, vertAlign: "middle" },
        columns: [
          { title: "Rank", field: "rank", width: 74, hozAlign: "center", sorter: "number" },
          { title: "Model", field: "model", minWidth: 155, widthGrow: 2,
            formatter(cell) {
              const model = modelMap.get(cell.getValue());
              const link = document.createElement("a");
              link.textContent = model.name;
              link.href = new URL(model.doc, siteURL).href;
              return link;
            } },
          { title: "Mean ± std", titleDownload: "mean", field: "mean", minWidth: 190, widthGrow: 2,
            hozAlign: "right", sorter: "number", headerTooltip: metric.description,
            tooltip: metric.description,
            formatter(cell) {
              return number.format(cell.getValue()) + " ± " + number.format(cell.getRow().getData().std);
            } },
          { title: "Seeds", field: "n_seeds", minWidth: 80, hozAlign: "right", sorter: "number" },
          { title: "Epochs", field: "epochs", minWidth: 86, hozAlign: "right", sorter: "number",
            headerTooltip: "Configured maximum training epochs. Early stopping can finish a seed earlier." },
          { title: "std", field: "std", visible: false, download: true },
          { title: "dataset", field: "dataset", visible: false, download: true },
          { title: "metric", field: "metric", visible: false, download: true },
          { title: "easy_tpp_version", field: "easy_tpp_version", visible: false, download: true },
          { title: "config_hash", field: "config_hash", visible: false, download: true },
        ],
      });
      table = current;
      current.on("tableBuilt", () => {
        if (table === current) download.disabled = false;
      });
    }

    help.addEventListener("click", () => {
      const expanded = help.getAttribute("aria-expanded") !== "true";
      help.setAttribute("aria-expanded", String(expanded));
      description.classList.toggle("is-emphasized", expanded);
    });
    selector.addEventListener("change", render);
    download.addEventListener("click", () => {
      if (table && !download.disabled) {
        table.download("csv", "easytpp-" + selectedDataset + "-" + selector.value + ".csv", { bom: true }, "active");
      }
    });

    fetch(dataURL).then((response) => {
      if (!response.ok) throw new Error("Leaderboard request failed.");
      return response.json();
    }).then(validate).then((data) => {
      payload = data;
      selectedDataset = data.datasets[0].id;
      selector.replaceChildren();
      data.metrics.forEach((metric) => {
        const option = document.createElement("option");
        option.value = metric.id;
        option.textContent = metric.label + (metric.direction === "higher" ? " ↑" : " ↓");
        selector.append(option);
      });
      selector.disabled = false;
      tabs.replaceChildren();
      tabButtons = data.datasets.map((dataset, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.id = "dataset-" + index;
        button.dataset.dataset = dataset.id;
        button.setAttribute("role", "tab");
        button.setAttribute("aria-controls", panel.id);
        button.textContent = dataset.label;
        button.addEventListener("click", () => {
          selectedDataset = dataset.id;
          render();
        });
        button.addEventListener("keydown", (event) => {
          let target;
          if (event.key === "ArrowRight") target = (index + 1) % tabButtons.length;
          if (event.key === "ArrowLeft") target = (index + tabButtons.length - 1) % tabButtons.length;
          if (event.key === "Home") target = 0;
          if (event.key === "End") target = tabButtons.length - 1;
          if (target !== undefined) {
            event.preventDefault();
            tabButtons[target].focus();
            tabButtons[target].click();
          }
        });
        tabs.append(button);
        return button;
      });
      render();
    }).catch(() => {
      showState("The leaderboard data could not load.", "Reload the page to retry, or consult the leaderboard data contract.", true);
    });

    const copy = document.getElementById("copy-install");
    copy.addEventListener("click", async () => {
      const command = document.getElementById("install-command");
      const status = document.getElementById("copy-status");
      try {
        await navigator.clipboard.writeText(command.textContent);
        copy.textContent = "Copied";
        status.textContent = "Install command copied.";
        setTimeout(() => { copy.textContent = "Copy"; }, 2000);
      } catch {
        const selection = window.getSelection();
        const range = document.createRange();
        range.selectNodeContents(command);
        selection.removeAllRanges();
        selection.addRange(range);
        status.textContent = "Command selected. Press Control+C or Command+C to copy.";
      }
    });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
