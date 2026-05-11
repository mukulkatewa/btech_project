const dashboardData = window.OTDR_DASHBOARD_DATA;

if (!dashboardData || !Array.isArray(dashboardData.cases)) {
  throw new Error("Dashboard data is missing.");
}

const state = {
  activeId: dashboardData.cases[0].id,
};

const elements = {
  heroStats: document.getElementById("hero-stats"),
  caseGrid: document.getElementById("case-grid"),
  graphTitle: document.getElementById("graph-title"),
  graphFooter: document.getElementById("graph-footer"),
  insightTitle: document.getElementById("insight-title"),
  predictionLabel: document.getElementById("prediction-label"),
  confidenceValue: document.getElementById("confidence-value"),
  confidenceCaption: document.getElementById("confidence-caption"),
  faultLocation: document.getElementById("fault-location"),
  faultSpan: document.getElementById("fault-span"),
  actionCopy: document.getElementById("action-copy"),
  plainLanguage: document.getElementById("plain-language"),
  faultSummary: document.getElementById("fault-summary"),
  evidenceList: document.getElementById("evidence-list"),
  channelGrid: document.getElementById("channel-grid"),
  notesList: document.getElementById("notes-list"),
  traceCanvas: document.getElementById("trace-canvas"),
  dasCanvas: document.getElementById("das-canvas"),
  sopCanvas: document.getElementById("sop-canvas"),
  powerCanvas: document.getElementById("power-canvas"),
};

function getCaseById(id) {
  return dashboardData.cases.find((entry) => entry.id === id) || dashboardData.cases[0];
}

function formatPercent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatLocation(value) {
  return value == null ? "No clear fault point" : `${value.toFixed(2)} km`;
}

function formatLabel(value) {
  return value.replace(/_/g, " ").replace(/\b\w/g, (char) => char.toUpperCase());
}

function renderHeroStats() {
  const metrics = dashboardData.meta.metrics;
  const cards = [
    {
      label: "Model test accuracy",
      value: formatPercent(metrics.testAccuracy),
      note: `Best validation: ${formatPercent(metrics.bestValAccuracy)}`,
    },
    {
      label: "Window size",
      value: `${dashboardData.meta.windowDurationMs} ms`,
      note: `${dashboardData.meta.windowSamples} samples at ${dashboardData.meta.sampleRateHz} Hz`,
    },
    {
      label: "Fiber view",
      value: `${dashboardData.meta.fiberLengthKm.toFixed(1)} km`,
      note: "Simple OTDR-style display scale",
    },
  ];

  elements.heroStats.innerHTML = cards
    .map(
      (card) => `
        <article class="metric-card">
          <p class="small-label">${card.label}</p>
          <strong>${card.value}</strong>
          <p class="muted">${card.note}</p>
        </article>
      `,
    )
    .join("");
}

function renderCaseButtons() {
  elements.caseGrid.innerHTML = dashboardData.cases
    .map((entry) => {
      const active = entry.id === state.activeId ? "active" : "";
      const chipClass = entry.predictedLabel === "normal" ? "status-chip" : "status-chip alert";
      return `
        <button class="case-button ${active}" data-case-id="${entry.id}">
          <span class="top-chip">Expected: ${formatLabel(entry.expectedLabel)}</span>
          <h3>${formatLabel(entry.predictedLabel)}</h3>
          <p>${entry.plainLanguage}</p>
          <p><span class="${chipClass}">${formatPercent(entry.confidence)} confidence</span></p>
        </button>
      `;
    })
    .join("");

  elements.caseGrid.querySelectorAll(".case-button").forEach((button) => {
    button.addEventListener("click", () => {
      state.activeId = button.dataset.caseId;
      renderCaseButtons();
      renderActiveCase();
    });
  });
}

function renderGraphFooter(activeCase) {
  const footerCards = [
    {
      label: "Predicted event",
      value: formatLabel(activeCase.predictedLabel),
      note: activeCase.match ? "Matches the generated scenario" : "Different from the generated scenario",
    },
    {
      label: "Fault location",
      value: formatLocation(activeCase.fault.fault_location_km),
      note: activeCase.fault.summary,
    },
    {
      label: "Severity",
      value: formatLabel(activeCase.fault.severity),
      note: activeCase.fault.span,
    },
  ];

  elements.graphFooter.innerHTML = footerCards
    .map(
      (card) => `
        <article class="footer-card">
          <p class="small-label">${card.label}</p>
          <p class="channel-number">${card.value}</p>
          <p class="muted">${card.note}</p>
        </article>
      `,
    )
    .join("");
}

function renderEvidence(items) {
  elements.evidenceList.innerHTML = items.map((item) => `<li>${item}</li>`).join("");
}

function renderChannelStats(activeCase) {
  const channelOrder = ["das", "sop", "power"];
  elements.channelGrid.innerHTML = channelOrder
    .map((key) => {
      const stat = activeCase.channelStats[key];
      return `
        <article class="channel-card">
          <p class="small-label">${stat.label}</p>
          <p class="channel-number">${stat.range.toFixed(3)}</p>
          <p class="channel-label">Range</p>
          <p class="muted">Min ${stat.min.toFixed(3)} | Max ${stat.max.toFixed(3)}</p>
        </article>
      `;
    })
    .join("");
}

function renderNotes() {
  elements.notesList.innerHTML = dashboardData.meta.notes.map((item) => `<li>${item}</li>`).join("");
}

function drawAxes(ctx, width, height, padding, xTicks, yTicks, xLabel, yLabel) {
  ctx.strokeStyle = "#b9b0a3";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padding.left, padding.top);
  ctx.lineTo(padding.left, height - padding.bottom);
  ctx.lineTo(width - padding.right, height - padding.bottom);
  ctx.stroke();

  ctx.fillStyle = "#5f6d73";
  ctx.font = '12px "Trebuchet MS", sans-serif';
  ctx.textAlign = "center";

  xTicks.forEach((tick) => {
    ctx.beginPath();
    ctx.moveTo(tick.x, height - padding.bottom);
    ctx.lineTo(tick.x, height - padding.bottom + 6);
    ctx.stroke();
    ctx.fillText(tick.label, tick.x, height - padding.bottom + 20);
  });

  ctx.textAlign = "right";
  yTicks.forEach((tick) => {
    ctx.beginPath();
    ctx.moveTo(padding.left - 6, tick.y);
    ctx.lineTo(padding.left, tick.y);
    ctx.stroke();
    ctx.fillText(tick.label, padding.left - 10, tick.y + 4);
  });

  ctx.save();
  ctx.fillStyle = "#42565c";
  ctx.textAlign = "center";
  ctx.fillText(xLabel, (padding.left + width - padding.right) / 2, height - 12);
  ctx.translate(18, (padding.top + height - padding.bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
}

function drawMainTrace(activeCase) {
  const canvas = elements.traceCanvas;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const padding = { top: 28, right: 20, bottom: 40, left: 60 };
  const xValues = activeCase.trace.distanceKm;
  const yValues = activeCase.trace.powerDb;

  const xMin = xValues[0];
  const xMax = xValues[xValues.length - 1];
  const yMin = Math.min(...yValues) - 0.1;
  const yMax = Math.max(...yValues) + 0.1;

  const xToCanvas = (value) => padding.left + ((value - xMin) / (xMax - xMin)) * (width - padding.left - padding.right);
  const yToCanvas = (value) => height - padding.bottom - ((value - yMin) / (yMax - yMin || 1)) * (height - padding.top - padding.bottom);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#fdf8ef";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(143, 131, 112, 0.18)";
  ctx.lineWidth = 1;
  for (let i = 0; i < 5; i += 1) {
    const y = padding.top + (i / 4) * (height - padding.top - padding.bottom);
    ctx.beginPath();
    ctx.moveTo(padding.left, y);
    ctx.lineTo(width - padding.right, y);
    ctx.stroke();
  }

  const xTicks = Array.from({ length: 5 }, (_, index) => {
    const ratio = index / 4;
    const value = xMin + (xMax - xMin) * ratio;
    return { x: xToCanvas(value), label: `${value.toFixed(1)} km` };
  });
  const yTicks = Array.from({ length: 5 }, (_, index) => {
    const ratio = index / 4;
    const value = yMin + (yMax - yMin) * (1 - ratio);
    return { y: yToCanvas(value), label: `${value.toFixed(2)}` };
  });
  drawAxes(ctx, width, height, padding, xTicks, yTicks, "Fiber distance", "Relative power (dB)");

  ctx.strokeStyle = "#0e7c66";
  ctx.lineWidth = 3;
  ctx.beginPath();
  yValues.forEach((value, index) => {
    const x = xToCanvas(xValues[index]);
    const y = yToCanvas(value);
    if (index === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();

  if (activeCase.fault.fault_location_km != null) {
    const markerX = xToCanvas(activeCase.fault.fault_location_km);
    const markerIndex = activeCase.fault.fault_index || 0;
    const markerY = yToCanvas(yValues[markerIndex]);

    ctx.setLineDash([6, 6]);
    ctx.strokeStyle = "#bf3a30";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(markerX, padding.top);
    ctx.lineTo(markerX, height - padding.bottom);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#bf3a30";
    ctx.beginPath();
    ctx.arc(markerX, markerY, 6, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#7c261f";
    ctx.font = '13px Georgia, serif';
    ctx.fillText(`Fault near ${activeCase.fault.fault_location_km.toFixed(2)} km`, Math.min(markerX + 70, width - 120), Math.max(markerY - 18, 30));
  }
}

function drawMiniTrace(canvas, values, color) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const padding = 8;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const yRange = max - min || 1;

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#f9f3e9";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "rgba(143, 131, 112, 0.2)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  values.forEach((value, index) => {
    const x = padding + (index / (values.length - 1)) * (width - padding * 2);
    const y = height - padding - ((value - min) / yRange) * (height - padding * 2);
    if (index === 0) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
}

function renderActiveCase() {
  const activeCase = getCaseById(state.activeId);
  elements.graphTitle.textContent = `OTDR-style power trace: ${formatLabel(activeCase.predictedLabel)}`;
  elements.insightTitle.textContent = formatLabel(activeCase.predictedLabel);
  elements.predictionLabel.textContent = formatLabel(activeCase.predictedLabel);
  elements.confidenceValue.textContent = formatPercent(activeCase.confidence);
  elements.confidenceCaption.textContent = `Model confidence for this event. Top alternative: ${formatLabel(activeCase.top3[1].label)} at ${formatPercent(activeCase.top3[1].probability)}.`;
  elements.faultLocation.textContent = formatLocation(activeCase.fault.fault_location_km);
  elements.faultSpan.textContent = activeCase.fault.span;
  elements.actionCopy.textContent = activeCase.action;
  elements.plainLanguage.textContent = activeCase.plainLanguage;
  elements.faultSummary.textContent = activeCase.fault.summary;

  renderEvidence(activeCase.fault.evidence);
  renderChannelStats(activeCase);
  renderGraphFooter(activeCase);
  drawMainTrace(activeCase);
  drawMiniTrace(elements.dasCanvas, activeCase.trace.das, "#b55239");
  drawMiniTrace(elements.sopCanvas, activeCase.trace.sop, "#805a25");
  drawMiniTrace(elements.powerCanvas, activeCase.trace.power, "#0e7c66");
}

renderHeroStats();
renderCaseButtons();
renderNotes();
renderActiveCase();
