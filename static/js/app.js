async function loadModelInfo() {
  const meta = document.getElementById("model-meta");
  try {
    const res = await fetch("/model-info");
    const data = await res.json();

    meta.innerHTML = "";
    const top = Object.entries(data.feature_importance || {}).slice(0, 3);

    const items = [
      `Status: ${data.status || "unknown"}`,
      `Training Rows: ${data.training_rows || "n/a"}`,
      `Features: ${(data.features || []).join(", ")}`,
      ...top.map(([k, v]) => `Top Driver: ${k} (${(v * 100).toFixed(1)}%)`),
    ];

    items.forEach((txt) => {
      const li = document.createElement("li");
      li.textContent = txt;
      meta.appendChild(li);
    });
  } catch (err) {
    meta.innerHTML = "<li>Could not load model metadata.</li>";
  }
}

function formatCurrency(value) {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(value);
}

async function handlePredict(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const status = document.getElementById("status");
  const priceEl = document.getElementById("price");

  const payload = {};
  const formData = new FormData(form);
  formData.forEach((value, key) => {
    payload[key] = Number(value);
  });

  status.textContent = "Running prediction...";

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Prediction failed");
    }

    priceEl.textContent = formatCurrency(data.predicted_sale_price);
    status.textContent = "Prediction complete.";
  } catch (err) {
    status.textContent = `Error: ${err.message}`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  loadModelInfo();
  document.getElementById("predict-form").addEventListener("submit", handlePredict);
});
