(function () {
  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(x) {
    return Math.round(Math.min(1, Math.max(0, x)) * 1000) / 10;
  }

  function renderResult(data) {
    const prob = typeof data.prob_fake === "number" ? data.prob_fake : 0;
    const label = data.label || "—";
    const isFake = label === "FAKE";
    let extra = "";
    if (data.modality === "video" && typeof data.mean_prob_fake === "number") {
      extra =
        "<p class=\"result-meta\">Mean P(fake): " +
        pct(data.mean_prob_fake) +
        "% · Max P(fake): " +
        pct(data.max_prob_fake) +
        "%</p>";
    }
    return (
      '<div class="result-card">' +
      '<p class="result-label ' +
      (isFake ? "fake" : "real") +
      '">' +
      escapeHtml(label) +
      "</p>" +
      '<p class="result-meta">P(synthetic): <strong>' +
      pct(prob) +
      "%</strong></p>" +
      extra +
      '<div class="result-bar" role="presentation"><div class="result-bar-fill" style="width:' +
      pct(prob) +
      '%"></div></div>' +
      "</div>"
    );
  }

  document.querySelectorAll(".tab").forEach(function (tab) {
    tab.addEventListener("click", function () {
      var mod = tab.getAttribute("data-mod");
      document.querySelectorAll(".tab").forEach(function (t) {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      document.querySelectorAll(".panel").forEach(function (p) {
        p.classList.add("hidden");
      });
      var panel = document.getElementById("panel-" + mod);
      if (panel) panel.classList.remove("hidden");
    });
  });

  document.querySelectorAll(".upload-form").forEach(function (form) {
    form.addEventListener("submit", async function (e) {
      e.preventDefault();
      var modality = form.getAttribute("data-modality");
      var fileInput = form.querySelector('input[type="file"]');
      var resultEl = document.getElementById("result");
      if (!fileInput || !fileInput.files || !fileInput.files.length) {
        resultEl.innerHTML = '<p class="result-error">Choose a file first.</p>';
        return;
      }
      var fd = new FormData();
      fd.append("file", fileInput.files[0]);
      resultEl.innerHTML = '<p class="result-loading">Analyzing…</p>';
      try {
        var res = await fetch("/api/predict/" + modality, {
          method: "POST",
          body: fd,
        });
        var data = await res.json();
        if (!data.ok) {
          resultEl.innerHTML =
            '<p class="result-error">' + escapeHtml(data.error || "Request failed") + "</p>";
          return;
        }
        resultEl.innerHTML = renderResult(data);
      } catch (err) {
        resultEl.innerHTML =
          '<p class="result-error">' + escapeHtml(err.message || String(err)) + "</p>";
      }
    });
  });
})();
