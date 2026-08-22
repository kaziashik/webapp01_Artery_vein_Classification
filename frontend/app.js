(() => {
  const fileInput = document.getElementById("fileInput");
  const dropzone = document.getElementById("dropzone");
  const fileMeta = document.getElementById("fileMeta");
  const runBtn = document.getElementById("runBtn");
  const clearBtn = document.getElementById("clearBtn");
  const downloadBtn = document.getElementById("downloadBtn");
  const progress = document.getElementById("progress");
  const errorBox = document.getElementById("errorBox");
  const results = document.getElementById("results");
  const separation = document.getElementById("separation");
  const imgOriginal = document.getElementById("imgOriginal");
  const imgLabel = document.getElementById("imgLabel");
  const imgOverlay = document.getElementById("imgOverlay");
  const imgArteryMask = document.getElementById("imgArteryMask");
  const imgVeinMask = document.getElementById("imgVeinMask");
  const imgArterySkel = document.getElementById("imgArterySkel");
  const imgVeinSkel = document.getElementById("imgVeinSkel");
  const tortStats = document.getElementById("tortStats");
  const dlArtery = document.getElementById("dlArtery");
  const dlVein = document.getElementById("dlVein");
  const timing = document.getElementById("timing");
  const modeChip = document.getElementById("modeChip");

  let selectedFile = null;
  let lastObjectUrl = null;

  function showError(msg) {
    errorBox.textContent = msg || "Something went wrong.";
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.hidden = true;
    errorBox.textContent = "";
  }

  function setBusy(busy) {
    runBtn.disabled = busy || !selectedFile;
    clearBtn.disabled = busy;
    progress.hidden = !busy;
    fileInput.disabled = busy;
  }

  function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("Please select an image file (JPG, PNG, …).");
      return;
    }
    clearError();
    selectedFile = file;
    fileMeta.textContent = `${file.name} · ${formatSize(file.size)}`;
    dropzone.classList.add("has-file");
    runBtn.disabled = false;
    clearBtn.disabled = false;
    downloadBtn.hidden = true;
    results.hidden = true;
    if (separation) separation.hidden = true;

    if (lastObjectUrl) URL.revokeObjectURL(lastObjectUrl);
    lastObjectUrl = URL.createObjectURL(file);
    imgOriginal.src = lastObjectUrl;
  }

  function clearAll() {
    selectedFile = null;
    fileInput.value = "";
    fileMeta.textContent = "No file selected";
    dropzone.classList.remove("has-file");
    runBtn.disabled = true;
    clearBtn.disabled = true;
    downloadBtn.hidden = true;
    results.hidden = true;
    if (separation) separation.hidden = true;
    if (tortStats) tortStats.innerHTML = "";
    if (dlArtery) dlArtery.hidden = true;
    if (dlVein) dlVein.hidden = true;
    clearError();
    if (lastObjectUrl) {
      URL.revokeObjectURL(lastObjectUrl);
      lastObjectUrl = null;
    }
    imgOriginal.removeAttribute("src");
    imgLabel.removeAttribute("src");
    imgOverlay.removeAttribute("src");
  }

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) setFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) setFile(file);
  });

  clearBtn.addEventListener("click", clearAll);

  runBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    clearError();
    setBusy(true);
    try {
      const form = new FormData();
      form.append("file", selectedFile, selectedFile.name);
      const res = await fetch("/api/predict", { method: "POST", body: form });
      let data;
      try {
        data = await res.json();
      } catch {
        throw new Error(`Server error (${res.status})`);
      }
      if (!res.ok || !data.ok) {
        throw new Error(data.detail || data.error || `Prediction failed (${res.status})`);
      }

      imgOriginal.src = `data:image/png;base64,${data.images.original}`;
      imgLabel.src = `data:image/png;base64,${data.images.label}`;
      imgOverlay.src = `data:image/png;base64,${data.images.overlay}`;
      results.hidden = false;

      downloadBtn.hidden = false;
      downloadBtn.href = data.download_url;
      downloadBtn.download = data.download_name || "av_label.png";

      const sep = data.separation || {};
      const imgs = data.images || {};
      const aMask = sep.artery_mask || imgs.artery_mask;
      const vMask = sep.vein_mask || imgs.vein_mask;
      const aSkel = sep.artery_skel_od || imgs.artery_skel_od;
      const vSkel = sep.vein_skel_od || imgs.vein_skel_od;
      if (aMask && imgArteryMask) {
        imgArteryMask.src = `data:image/png;base64,${aMask}`;
        imgVeinMask.src = `data:image/png;base64,${vMask}`;
        imgArterySkel.src = `data:image/png;base64,${aSkel}`;
        imgVeinSkel.src = `data:image/png;base64,${vSkel}`;
      }
      if (separation) separation.hidden = false;
      const t = data.tortuosity || {};
      const a = t.artery || {};
      const v = t.vein || {};
      if (tortStats) {
        tortStats.innerHTML = `
          <div class="tort-card artery">
            <h3>Artery tortuosity</h3>
            <div class="val">${a.mean_tortuosity != null ? a.mean_tortuosity : "—"}</div>
            <div class="sub">${a.count || 0} vessels · curve / straight</div>
          </div>
          <div class="tort-card vein">
            <h3>Vein tortuosity</h3>
            <div class="val">${v.mean_tortuosity != null ? v.mean_tortuosity : "—"}</div>
            <div class="sub">${v.count || 0} vessels · curve / straight</div>
          </div>
          <div class="tort-card">
            <h3>Optic disc</h3>
            <div class="val">${t.od_radius != null ? "r=" + t.od_radius : "—"}</div>
            <div class="sub">center ${Array.isArray(t.od_center) ? t.od_center.join(", ") : ""}</div>
          </div>`;
      }
      if (dlArtery && data.job_id) {
        dlArtery.hidden = !aMask;
        dlVein.hidden = !vMask;
        dlArtery.href = `/api/download/${data.job_id}?kind=artery_mask`;
        dlVein.href = `/api/download/${data.job_id}?kind=vein_mask`;
        dlArtery.download = "artery_mask.png";
        dlVein.download = "vein_mask.png";
      }

      const mode = (data.meta && data.meta.mode) || "unknown";
      timing.textContent = `Done in ${data.elapsed_sec}s · mode: ${mode}` +
        (data.meta && data.meta.device ? ` · device: ${data.meta.device}` : "");

      if (mode === "vcnet") {
        modeChip.textContent = "VC-Net";
        modeChip.className = "status-chip vcnet";
      } else if (mode === "label_guided") {
        modeChip.textContent = "Label-guided";
        modeChip.className = "status-chip vcnet";
      } else {
        modeChip.textContent = "Demo fallback";
        modeChip.className = "status-chip demo";
      }

      results.scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch (err) {
      showError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  });

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (!data.ok) {
        modeChip.textContent = "Unavailable";
        modeChip.className = "status-chip";
        return;
      }
      if (data.mode === "vcnet") {
        modeChip.textContent = `VC-Net · ${data.device}`;
        modeChip.className = "status-chip vcnet";
      } else if (data.mode === "label_guided") {
        modeChip.textContent = `Label-guided · ${data.device}`;
        modeChip.className = "status-chip vcnet";
      } else {
        modeChip.textContent = `Demo mode · ${data.device}`;
        modeChip.className = "status-chip demo";
      }
    } catch {
      modeChip.textContent = "Server offline";
      modeChip.className = "status-chip";
    }
  }

  loadHealth();
})();
