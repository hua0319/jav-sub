// Workspace storage usage scanner and confirmed cleanup modal controller.

import { appendLogLine, byId, showToast } from './dom.js';
import { requestJson } from './api.js';
import { bindModalDismiss, promoteModalToTop } from './modals_jobs.js';

function formatStorageBytes(numBytes) {
  const size = Math.max(0, Number(numBytes) || 0);
  if (size >= 1024 ** 3) return `${(size / 1024 ** 3).toFixed(2)} GB`;
  if (size >= 1024 ** 2) return `${(size / 1024 ** 2).toFixed(1)} MB`;
  if (size >= 1024) return `${(size / 1024).toFixed(0)} KB`;
  return `${size} B`;
}

export function createStorageController({ fetchFullJobsSnapshot }) {
  const btnTrigger = byId('btn-storage-trigger');
  const modal = byId('storage-modal');
  const btnClose = byId('btn-storage-close');
  const cleaningBadge = byId('storage-cleaning-badge');
  const totalSizeEl = byId('storage-total-size');
  const loadingEl = byId('storage-loading');
  const contentEl = byId('storage-content');
  const recListEl = byId('storage-recommended-list');
  const advDetailsEl = byId('storage-advanced-details');
  const advMetaEl = byId('storage-advanced-meta');
  const advListEl = byId('storage-advanced-list');
  const modelsWrapEl = byId('storage-obsolete-models-wrap');
  const modelsSizeEl = byId('storage-obsolete-models-size');
  const modelDisabledHintEl = byId('storage-model-disabled-hint');
  const modelsListEl = byId('storage-obsolete-models-list');
  const pausedHintEl = byId('storage-paused-hint');
  const protectedMetaEl = byId('storage-protected-meta');
  const btnOpenModels = byId('btn-storage-open-models');
  const blockedHintEl = byId('storage-blocked-hint');
  const lastResultEl = byId('storage-last-result');
  const btnRefresh = byId('btn-storage-refresh');
  const btnClean = byId('btn-storage-clean');
  const btnConfirmCancel = byId('btn-storage-confirm-cancel');
  const btnConfirmRun = byId('btn-storage-confirm-run');

  let summary = null;
  let loading = false;
  let cleaning = false;
  let confirming = false;
  let awaitingResult = false;
  let lastSeq = 0;
  let lastFinishedSeq = 0;
  let lastAnnouncedSeq = 0;
  let lastAnnouncedFinishedAt = 0;
  let scanReqId = 0;

  function resetConfirm() {
    confirming = false;
    btnClean.hidden = false;
    btnConfirmCancel.hidden = true;
    btnConfirmRun.hidden = true;
  }

  function clearRenderedLists() {
    recListEl.replaceChildren();
    advListEl.replaceChildren();
    modelsListEl.replaceChildren();
  }

  function getSelectedItems() {
    const categories = [];
    const modelItemIds = [];
    let selectedBytes = 0;
    let asrCacheChecked = false;
    if (loading || !summary) {
      return { categories, modelItemIds, selectedBytes, asrCacheChecked };
    }
    modal.querySelectorAll('input[data-storage-cat]').forEach((box) => {
      if (box.checked && !box.disabled) {
        const cid = box.dataset.storageCat;
        categories.push(cid);
        selectedBytes += Number(box.dataset.storageBytes || 0);
        if (cid === 'asr_cache') asrCacheChecked = true;
      }
    });
    modal.querySelectorAll('input[data-storage-model]').forEach((box) => {
      if (box.checked && !box.disabled) {
        modelItemIds.push(box.dataset.storageModel);
        selectedBytes += Number(box.dataset.storageBytes || 0);
      }
    });
    return { categories, modelItemIds, selectedBytes, asrCacheChecked };
  }

  function syncActionState() {
    cleaningBadge.hidden = !cleaning;
    btnClose.disabled = cleaning;
    btnRefresh.disabled = cleaning || loading;
    btnOpenModels.disabled = cleaning;

    modal.querySelectorAll('input[type="checkbox"]').forEach((box) => {
      const empty = box.dataset.storageEmpty === '1';
      box.disabled = cleaning || loading || empty;
      const row = box.closest('.storage-row');
      if (row) row.classList.toggle('is-disabled', box.disabled);
    });

    const { categories, modelItemIds, selectedBytes, asrCacheChecked } = getSelectedItems();
    const hasSelection = categories.length > 0 || modelItemIds.length > 0;
    const canClean = !loading && Boolean(summary?.can_clean) && !cleaning;

    pausedHintEl.hidden = !(!loading && Boolean(summary?.has_paused_jobs) && asrCacheChecked);

    if (cleaning) {
      resetConfirm();
      btnClean.disabled = true;
      btnClean.textContent = '正在清理...';
      btnConfirmRun.disabled = true;
      return;
    }

    if (loading || !summary) {
      resetConfirm();
      btnClean.textContent = '清理所选';
      btnClean.disabled = true;
      btnConfirmRun.disabled = true;
      return;
    }

    btnClean.textContent = hasSelection
      ? `清理所选（约 ${formatStorageBytes(selectedBytes)}）`
      : '清理所选';
    btnClean.disabled = !canClean || !hasSelection;
    if (!hasSelection || !canClean) {
      resetConfirm();
    }
    btnConfirmRun.disabled = !canClean || !hasSelection;
    btnConfirmCancel.disabled = cleaning;
  }

  function buildCheckboxRow({ attrName, id, title, desc, bytes, sizeLabel, files, checked }) {
    const label = document.createElement('label');
    const isEmpty = bytes <= 0 && files <= 0;
    label.className = `storage-row${isEmpty ? ' is-disabled' : ''}`;

    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.dataset[attrName] = id;
    checkbox.dataset.storageBytes = String(bytes);
    checkbox.dataset.storageEmpty = isEmpty ? '1' : '0';
    checkbox.checked = Boolean(checked && !isEmpty);
    checkbox.disabled = isEmpty || cleaning || loading;
    checkbox.addEventListener('change', () => {
      resetConfirm();
      syncActionState();
    });

    const main = document.createElement('div');
    main.className = 'storage-row-main';

    const head = document.createElement('div');
    head.className = 'storage-row-head';

    const titleEl = document.createElement('span');
    titleEl.className = 'storage-row-title';
    titleEl.textContent = title;

    const sizeEl = document.createElement('span');
    sizeEl.className = 'storage-row-size';
    sizeEl.textContent = files > 0 ? `${sizeLabel} · ${files} 个文件` : sizeLabel;

    head.appendChild(titleEl);
    head.appendChild(sizeEl);
    main.appendChild(head);

    if (desc) {
      const descEl = document.createElement('div');
      descEl.className = 'storage-row-desc';
      descEl.textContent = desc;
      main.appendChild(descEl);
    }

    label.appendChild(checkbox);
    label.appendChild(main);
    return label;
  }

  function renderLastResultBanner(res) {
    if (!res || !res.finished_at) {
      lastResultEl.hidden = true;
      lastResultEl.textContent = '';
      return;
    }
    if (res.error) {
      lastResultEl.hidden = false;
      lastResultEl.textContent = `上次清理失败：${res.error}`;
      return;
    }
    const skipText = res.skipped_files > 0 ? `，跳过 ${res.skipped_files} 个占用或受保护项` : '';
    lastResultEl.hidden = false;
    lastResultEl.textContent = `上次清理：共删除 ${res.deleted_files} 个文件，释放约 ${res.freed_size_label}${skipText}。`;
  }

  function renderSummary(data) {
    const seq = Number(data.seq || 0);
    const dataCleaning = Boolean(data.cleaning);
    const resSeq = Number(data.last_result?.seq || 0);
    if (seq > lastSeq) lastSeq = seq;
    if (!dataCleaning && resSeq > 0) {
      lastFinishedSeq = Math.max(lastFinishedSeq, resSeq);
    }
    summary = data;
    loading = false;
    if (!(dataCleaning && seq > 0 && seq <= lastFinishedSeq)) {
      cleaning = dataCleaning;
    }
    totalSizeEl.textContent = data.total_tracked_size_label || '--';

    clearRenderedLists();

    let advBytes = 0;
    for (const cat of data.categories || []) {
      const row = buildCheckboxRow({
        attrName: 'storageCat',
        id: cat.id,
        title: cat.label,
        desc: cat.description,
        bytes: Number(cat.bytes || 0),
        sizeLabel: cat.size_label || '0 B',
        files: Number(cat.files || 0),
        checked: Boolean(cat.default_checked),
      });
      if (cat.group === 'recommended') {
        recListEl.appendChild(row);
      } else {
        advBytes += Number(cat.bytes || 0);
        advListEl.appendChild(row);
      }
    }

    const obsoleteModels = data.obsolete_models || [];
    const modelDisabledReason = String(data.model_cleanup_disabled_reason || '');
    advBytes += Number(data.obsolete_models_bytes || 0);
    advMetaEl.textContent = formatStorageBytes(advBytes);

    if (obsoleteModels.length > 0 || modelDisabledReason) {
      modelsWrapEl.hidden = false;
      modelsSizeEl.textContent = data.obsolete_models_size_label || '0 B';
      modelDisabledHintEl.hidden = !modelDisabledReason;
      modelDisabledHintEl.textContent = modelDisabledReason;
      for (const item of obsoleteModels) {
        modelsListEl.appendChild(
          buildCheckboxRow({
            attrName: 'storageModel',
            id: item.id,
            title: item.label,
            desc: '',
            bytes: Number(item.bytes || 0),
            sizeLabel: item.size_label || '0 B',
            files: Number(item.files || 0),
            checked: false,
          })
        );
      }
    } else {
      modelsWrapEl.hidden = true;
    }

    const prot = data.protected_models || {};
    protectedMetaEl.textContent = `${prot.size_label || '0 B'} · ${Number(prot.files || 0)} 个文件（受保护，自动清理不会删除）`;

    const blocked = String(data.blocked_reason || '');
    blockedHintEl.hidden = !blocked;
    blockedHintEl.textContent = blocked;

    renderLastResultBanner(data.last_result);
    loading = false;
    loadingEl.hidden = true;
    contentEl.hidden = false;
    resetConfirm();
    syncActionState();
  }

  async function refreshSummary({ showLoading = false } = {}) {
    const reqId = ++scanReqId;
    loading = true;
    summary = null;
    resetConfirm();
    clearRenderedLists();
    if (showLoading) {
      totalSizeEl.textContent = '--';
      loadingEl.textContent = '正在统计存储占用...';
      loadingEl.hidden = false;
      contentEl.hidden = true;
    }
    syncActionState();
    try {
      const { data } = await requestJson('/api/storage/summary', { noCoalesce: true });
      if (reqId !== scanReqId) return;
      renderSummary(data);
    } catch (err) {
      if (reqId !== scanReqId) return;
      loading = false;
      summary = null;
      loadingEl.textContent = `统计失败：${err.message}`;
      loadingEl.hidden = false;
      contentEl.hidden = true;
      syncActionState();
      showToast(`统计存储空间失败：${err.message}`, 'error');
    }
  }

  function handleStorageState(st, { fromInit = false } = {}) {
    if (!st) return;
    const seq = Number(st.seq || 0);
    const isCleaning = Boolean(st.cleaning);
    const res = st.last_result || null;
    const resSeq = Number(res?.seq || 0);
    const finAt = Number(res?.finished_at || 0);

    if (seq > 0 && seq < lastSeq) return;
    if (isCleaning && seq > 0 && seq <= lastFinishedSeq) return;
    if (seq > lastSeq) lastSeq = seq;

    cleaning = isCleaning;

    if (fromInit && !awaitingResult) {
      if (resSeq > 0) lastAnnouncedSeq = Math.max(lastAnnouncedSeq, resSeq);
      if (finAt > 0) lastAnnouncedFinishedAt = Math.max(lastAnnouncedFinishedAt, finAt);
    }

    if (!isCleaning && res) {
      if (resSeq > 0) lastFinishedSeq = Math.max(lastFinishedSeq, resSeq);
      const isNewResult =
        (resSeq > 0 && resSeq > lastAnnouncedSeq)
        || (resSeq === 0 && finAt > lastAnnouncedFinishedAt);
      if (isNewResult) {
        if (resSeq > 0) lastAnnouncedSeq = Math.max(lastAnnouncedSeq, resSeq);
        if (finAt > 0) lastAnnouncedFinishedAt = Math.max(lastAnnouncedFinishedAt, finAt);
        awaitingResult = false;
        if (res.error) {
          showToast(`存储清理失败：${res.error}`, 'error');
        } else {
          const skipNote = res.skipped_files > 0 ? `（跳过 ${res.skipped_files} 个占用项）` : '';
          const msg = `已清理 ${res.deleted_files} 个文件，释放约 ${res.freed_size_label}${skipNote}`;
          showToast(msg, 'ok');
          appendLogLine(msg, 'info');
          fetchFullJobsSnapshot({ force: true });
        }
        if (!modal.hidden) {
          refreshSummary({ showLoading: false });
          return;
        }
      }
    }

    if (!modal.hidden) {
      if (res) renderLastResultBanner(res);
      syncActionState();
    }
  }

  btnTrigger.addEventListener('click', () => {
    promoteModalToTop(modal);
    modal.hidden = false;
    advDetailsEl.open = false;
    resetConfirm();
    refreshSummary({ showLoading: true });
  });

  function tryCloseModal() {
    if (cleaning) return;
    resetConfirm();
    modal.hidden = true;
  }

  bindModalDismiss(modal, tryCloseModal, [btnClose]);

  btnRefresh.addEventListener('click', () => {
    if (cleaning || loading) return;
    resetConfirm();
    refreshSummary({ showLoading: true });
  });

  btnOpenModels.addEventListener('click', async () => {
    try {
      await requestJson('/api/storage/open-models', { method: 'POST' });
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  btnClean.addEventListener('click', () => {
    if (btnClean.disabled || cleaning || loading || !summary) return;
    confirming = true;
    btnClean.hidden = true;
    btnConfirmCancel.hidden = false;
    btnConfirmRun.hidden = false;
    btnConfirmRun.disabled = false;
  });

  btnConfirmCancel.addEventListener('click', () => {
    if (cleaning) return;
    resetConfirm();
    syncActionState();
  });

  btnConfirmRun.addEventListener('click', async () => {
    if (!confirming || cleaning || loading || !summary) return;
    const { categories, modelItemIds } = getSelectedItems();
    if (categories.length === 0 && modelItemIds.length === 0) return;
    try {
      awaitingResult = true;
      cleaning = true;
      resetConfirm();
      syncActionState();
      const { data } = await requestJson('/api/storage/clean', {
        method: 'POST',
        body: { categories, model_item_ids: modelItemIds },
      });
      handleStorageState(data);
    } catch (err) {
      awaitingResult = false;
      cleaning = false;
      syncActionState();
      showToast(err.message, 'error');
    }
  });

  return { handleStorageState };
}
