const form = document.getElementById('predictForm');
const messageInput = document.getElementById('messageInput');
const resultCard = document.getElementById('resultCard');
const badge = document.getElementById('badge');
const confidence = document.getElementById('confidence');
const latency = document.getElementById('latency');
const historyBody = document.getElementById('historyBody');

const history = [];

const samples = {
  spam: "WINNER! You have won a £1,000 cash prize or a gift card. Call 09061701461 to claim now. Code: KL341.",
  ham: "Hey, are we still meeting at the library at 5 pm to finish the lab report?"
};

function setSample(type) {
  messageInput.value = samples[type];
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = messageInput.value.trim();
  if (!text) return;

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text })
    });
    const data = await res.json();

    if (data.error) {
      alert("Error: " + data.error);
      return;
    }

    // Display Result
    resultCard.classList.remove('hidden');
    if (data.is_spam) {
      badge.textContent = "SPAM";
      badge.className = "text-xl font-bold px-3 py-1 rounded-lg bg-rose-950 text-rose-400 border border-rose-800";
    } else {
      badge.textContent = "HAM (Legitimate)";
      badge.className = "text-xl font-bold px-3 py-1 rounded-lg bg-emerald-950 text-emerald-400 border border-emerald-800";
    }

    confidence.textContent = `${data.confidence_percentage}% Confidence`;
    latency.textContent = `${data.latency_ms} ms`;

    // Add to history
    history.unshift({
      snippet: text.length > 50 ? text.slice(0, 50) + "..." : text,
      prediction: data.prediction,
      is_spam: data.is_spam,
      confidence: `${data.confidence_percentage}%`,
      latency: `${data.latency_ms}ms`
    });

    renderHistory();
  } catch (err) {
    alert("Request failed. Please ensure the backend is running.");
  }
});

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, s => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[s]));
}

function renderHistory() {
  historyBody.innerHTML = history.slice(0, 10).map(item => `
    <tr>
      <td class="p-3">${escapeHtml(item.snippet)}</td>
      <td class="p-3">
        <span class="px-2 py-0.5 rounded text-[11px] font-semibold ${item.is_spam ? 'bg-rose-950 text-rose-400' : 'bg-emerald-950 text-emerald-400'}">
          ${item.prediction}
        </span>
      </td>
      <td class="p-3 font-mono">${item.confidence}</td>
      <td class="p-3 font-mono text-slate-400">${item.latency}</td>
    </tr>
  `).join('');
}
