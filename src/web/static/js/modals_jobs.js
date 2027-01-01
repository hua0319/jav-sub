// Shared modal dismiss/focus-trap stack and job-related modals (conflict, re-export, mux, degraded).

import { byId, showToast } from './dom.js';
import { requestJson } from './api.js';
import { buildDegradedReportText, formatDegradedRangeLine } from './jobs.js';

const PREVIEW_LIST_LIMIT = 200;

const registeredModals = [];
let keydownBound = false;

function getTopOpenModalEntry() {
  for (let i = registeredModals.length - 1; i >= 0; i -= 1) {
    const entry = registeredModals[i];
    if (entry.modal && !entry.modal.hidden) {
      return entry;
    }
  }
  return null;
}

function ensureModalKeydownListener() {
  if (keydownBound) return;
  keydownBound = true;
  document.addEventListener('keydown', (ev) => {
    const top = getTopOpenModalEntry();
    if (!top) return;
    if (ev.key === 'Escape') {
      ev.preventDefault();
      top.closeFn();
      return;
    }
    if (ev.key === 'Tab') {
      const focusables = Array.from(
        top.modal.querySelectorAll(
          'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
        )
      ).filter((el) => el.offsetParent !== null);
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (ev.shiftKey && (document.activeElement === first || !top.modal.contains(document.activeElement))) {
        ev.preventDefault();
        last.focus();
      } else if (!ev.shiftKey && (document.activeElement === last || !top.modal.contains(document.activeElement))) {
        ev.preventDefault();
        first.focus();
      }
    }
  });
}

export function promoteModalToTop(modal) {
  const idx = registeredModals.findIndex((entry) => entry.modal === modal);
  if (idx >= 0 && idx !== registeredModals.length - 1) {
    const [entry] = registeredModals.splice(idx, 1);
    registeredModals.push(entry);
  }
}

export function hasAnyOpenModal(excludeModal = null) {
  return Array.from(document.querySelectorAll('.modal-backdrop:not([hidden])')).some(
    (el) => el !== excludeModal
  );
}

export function bindModalDismiss(modal, closeFn, closeButtons = []) {
  for (const btn of closeButtons) {
    if (btn) btn.addEventListener('click', closeFn);
  }
  modal.addEventListener('click', (ev) => {
    if (ev.target === modal) closeFn();
  });
  registeredModals.push({ modal, closeFn });
  ensureModalKeydownListener();
}

export function initConflictModal() {
  const modal = byId('conflict-modal');
  const btnClose = byId('btn-conflict-close');
  const btnCancel = byId('btn-conflict-cancel');
  const btnConfirm = byId('btn-conflict-confirm');
  const summaryEl = byId('conflict-summary');
  const detailsEl = byId('conflict-files-details');
  const detailsSummaryEl = byId('conflict-files-summary');
  const filesListEl = byId('conflict-files-list');
  const optSkip = byId('conflict-opt-skip');
  const optRename = byId('conflict-opt-rename');
  const optOverwrite = byId('conflict-opt-overwrite');

  let resolver = null;
  let activePreflight = null;

  function selectedStrategy() {
    if (optRename.checked) return 'rename';
    if (optOverwrite.checked) return 'overwrite';
    return 'skip';
  }

  function syncConfirmButton() {
    if (!activePreflight) return;
    const strat = selectedStrategy();
    const count = strat === 'skip' ? Number(activePreflight.new_count || 0) : Number(activePreflight.total || 0);
    if (count <= 0) {
      btnConfirm.disabled = true;
      btnConfirm.textContent = '无可处理任务';
    } else {
      btnConfirm.disabled = false;
      btnConfirm.textContent = `开始处理 ${count} 个`;
    }
  }

  function finish(choice) {
    modal.hidden = true;
    const cb = resolver;
    resolver = null;
    activePreflight = null;
    if (cb) cb(choice);
  }

  [optSkip, optRename, optOverwrite].forEach((el) => {
    el.addEventListener('change', syncConfirmButton);
  });
  bindModalDismiss(modal, () => finish(null), [btnClose, btnCancel]);
  btnConfirm.addEventListener('click', () => {
    if (btnConfirm.disabled) return;
    finish(selectedStrategy());
  });

  return {
    ask(preflight) {
      if (resolver) finish(null);
      activePreflight = preflight;
      const total = Number(preflight.total || 0);
      const existingCount = Number(preflight.existing_count || 0);
      const newCount = Number(preflight.new_count || 0);
      const hasBatchDup = (preflight.existing || []).some((it) => it.reason === 'batch' || it.reason === 'active');
      summaryEl.textContent = hasBatchDup
        ? `已选择 ${total} 个文件，其中 ${existingCount} 个存在目标字幕冲突（已有文件或同输出名撞车），${newCount} 个无冲突。`
        : `已选择 ${total} 个文件，其中 ${existingCount} 个目标位置已存在同名字幕，${newCount} 个待处理。`;
      detailsEl.open = false;
      detailsSummaryEl.textContent = `查看存在冲突的 ${existingCount} 个文件`;
      const existingItems = preflight.existing || [];
      const renderConflictItems = (expanded) => {
        filesListEl.textContent = '';
        const visibleCount = expanded ? existingItems.length : Math.min(existingItems.length, PREVIEW_LIST_LIMIT);
        const frag = document.createDocumentFragment();
        for (let i = 0; i < visibleCount; i += 1) {
          const item = existingItems[i];
          const li = document.createElement('li');
          li.textContent = `${item.input_name} -> ${item.output_name}`;
          li.title = item.output_path || '';
          frag.appendChild(li);
        }
        if (existingItems.length > visibleCount) {
          const moreLi = document.createElement('li');
          moreLi.className = 'list-expand-row';
          const moreBtn = document.createElement('button');
          moreBtn.type = 'button';
          moreBtn.className = 'list-expand-btn';
          moreBtn.textContent = `展开其余 ${existingItems.length - visibleCount} 个冲突文件`;
          moreBtn.addEventListener('click', () => renderConflictItems(true));
          moreLi.appendChild(moreBtn);
          frag.appendChild(moreLi);
        }
        filesListEl.appendChild(frag);
      };
      renderConflictItems(false);
      optSkip.checked = true;
      optRename.checked = false;
      optOverwrite.checked = false;
      syncConfirmButton();
      promoteModalToTop(modal);
      modal.hidden = false;
      return new Promise((resolve) => {
        resolver = resolve;
      });
    },
  };
}

export function initReexportModal(onRecovered = null) {
  const modal = byId('reexport-modal');
  const btnClose = byId('btn-reexport-close');
  const btnCancel = byId('btn-reexport-cancel');
  const btnConfirm = byId('btn-reexport-confirm');
  const btnBrowse = byId('btn-reexport-browse');
  const titleEl = byId('reexport-job-title');
  const segEl = byId('reexport-mode-segmented');
  const modeInput = byId('reexport-mode');
  const noTrHintEl = byId('reexport-no-tr-hint');
  const outDirInput = byId('reexport-output-dir');

  let activeJob = null;
  let busy = false;

  function setMode(mode) {
    modeInput.value = mode;
    for (const btn of segEl.querySelectorAll('.seg-btn')) {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
  }

  function close() {
    if (busy) return;
    modal.hidden = true;
    activeJob = null;
  }

  segEl.addEventListener('click', (ev) => {
    const btn = ev.target.closest('.seg-btn');
    if (!btn || btn.disabled || !btn.dataset.mode) return;
    setMode(btn.dataset.mode);
  });

  btnBrowse.addEventListener('click', async () => {
    if (busy) return;
    btnBrowse.disabled = true;
    try {
      const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
      if (data && data.path) {
        outDirInput.value = data.path;
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnBrowse.disabled = false;
    }
  });

  bindModalDismiss(modal, close, [btnClose, btnCancel]);

  btnConfirm.addEventListener('click', async () => {
    if (!activeJob || busy) return;
    const outDir = outDirInput.value.trim();
    if (!outDir) {
      showToast('请先选择或填写保存文件夹', 'warn');
      return;
    }
    busy = true;
    btnConfirm.disabled = true;
    btnConfirm.textContent = '导出中...';
    try {
      const { data } = await requestJson(`/api/jobs/${encodeURIComponent(activeJob.id)}/reexport`, {
        method: 'POST',
        body: { mode: modeInput.value, output_dir: outDir },
      });
      showToast(`已另存字幕 -> ${data.output_name || data.output_path}`, 'ok');
      busy = false;
      close();
      if (data && data.recovered && typeof onRecovered === 'function') {
        onRecovered();
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      busy = false;
      btnConfirm.disabled = false;
      btnConfirm.textContent = '导出字幕';
    }
  });

  return {
    open(job) {
      activeJob = job;
      titleEl.textContent = job.video_name || job.id;
      const hasTr =
        job.status === 'export_failed'
          ? job.mode !== 'ja_only'
          : Boolean(job.archive_has_translation);
      const langLabel = job.target_lang || '简体中文';
      const btnZh = segEl.querySelector('[data-mode="zh"]');
      const btnBi = segEl.querySelector('[data-mode="bilingual"]');
      if (btnZh) {
        btnZh.textContent = langLabel;
        btnZh.disabled = !hasTr;
      }
      if (btnBi) {
        btnBi.disabled = !hasTr;
      }
      noTrHintEl.hidden = hasTr;
      setMode(hasTr ? (job.mode === 'bilingual' ? 'bilingual' : 'zh') : 'ja_only');
      outDirInput.value = job.output_dir || '';
      promoteModalToTop(modal);
      modal.hidden = false;
    },
  };
}

export function initMuxModal() {
  const modal = byId('mux-modal');
  const btnClose = byId('btn-mux-close');
  const btnCancel = byId('btn-mux-cancel');
  const btnConfirm = byId('btn-mux-confirm');
  const btnBrowse = byId('btn-mux-browse');
  const titleEl = byId('mux-job-title');
  const segEl = byId('mux-mode-segmented');
  const modeInput = byId('mux-mode');
  const modeHintEl = byId('mux-mode-hint');
  const noTrHintEl = byId('mux-no-tr-hint');
  const outDirInput = byId('mux-output-dir');
  const progressBox = byId('mux-progress-box');
  const progressLabel = byId('mux-progress-label');
  const progressFill = byId('mux-progress-fill');

  let activeJob = null;
  let starting = false;
  let running = false;
  let lastState = null;
  let lastSeq = 0;
  let lastFinishedSeq = 0;

  function isActiveJobRunning(st = lastState) {
    return Boolean(
      running
      && activeJob
      && st
      && String(st.job_id || '') === String(activeJob.id || '')
    );
  }

  function isOtherJobRunning(st = lastState) {
    return Boolean(
      running
      && activeJob
      && st
      && st.job_id
      && String(st.job_id) !== String(activeJob.id || '')
    );
  }

  function setMode(mode) {
    modeInput.value = mode;
    for (const btn of segEl.querySelectorAll('.seg-btn')) {
      const active = btn.dataset.mode === mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    }
    if (modeHintEl) {
      modeHintEl.hidden = mode !== 'dual';
    }
  }

  function syncUiState(st = lastState) {
    const thisRunning = isActiveJobRunning(st);
    const otherRunning = isOtherJobRunning(st);
    const isBusy = starting || thisRunning || otherRunning;
    btnConfirm.disabled = isBusy;
    btnConfirm.textContent = (starting || thisRunning) ? '封装中...' : '开始封装';
    btnBrowse.disabled = isBusy;
    outDirInput.disabled = isBusy;
    btnCancel.textContent = thisRunning ? '取消封装' : (otherRunning ? '关闭' : '取消');
    if (thisRunning) {
      progressBox.hidden = false;
      const pct = Math.max(0, Math.min(100, Math.round(((st && st.progress) || 0) * 100)));
      progressLabel.textContent = (st && st.message) || `正在无损封装 MKV（${pct}%）...`;
      progressFill.style.width = `${pct}%`;
    } else if (otherRunning) {
      progressBox.hidden = false;
      const otherName = (st && (st.video_name || st.job_id)) || '另一任务';
      progressLabel.textContent = `当前正在封装其他任务（${otherName}），请等待完成或从该任务取消。`;
      progressFill.style.width = '0%';
    } else {
      progressBox.hidden = true;
      progressFill.style.width = '0%';
    }
  }

  function closeModal() {
    if (starting) return;
    modal.hidden = true;
    activeJob = null;
  }

  segEl.addEventListener('click', (ev) => {
    if (starting || running) return;
    const btn = ev.target.closest('.seg-btn');
    if (!btn || btn.disabled || !btn.dataset.mode) return;
    setMode(btn.dataset.mode);
  });

  btnBrowse.addEventListener('click', async () => {
    if (starting || running) return;
    btnBrowse.disabled = true;
    try {
      const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
      if (data && data.path) {
        outDirInput.value = data.path;
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnBrowse.disabled = starting || running;
    }
  });

  bindModalDismiss(modal, closeModal, [btnClose]);
  btnCancel.addEventListener('click', async () => {
    if (isActiveJobRunning(lastState)) {
      btnCancel.disabled = true;
      try {
        await requestJson('/api/mux/cancel', {
          method: 'POST',
          body: {
            job_id: activeJob ? activeJob.id : '',
            mux_id: lastState ? (lastState.mux_id || '') : '',
          },
        });
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btnCancel.disabled = false;
      }
      return;
    }
    closeModal();
  });

  btnConfirm.addEventListener('click', async () => {
    if (!activeJob || starting || running) return;
    starting = true;
    syncUiState();
    try {
      const { data } = await requestJson(`/api/jobs/${encodeURIComponent(activeJob.id)}/mux`, {
        method: 'POST',
        body: { mode: modeInput.value, output_dir: outDirInput.value.trim() },
      });
      starting = false;
      syncUiState();
      handleMuxState(data, { fromInit: false });
    } catch (err) {
      starting = false;
      syncUiState();
      showToast(err.message, 'error');
    }
  });

  function handleMuxState(st, { fromInit = false } = {}) {
    if (!st || typeof st !== 'object') return;
    const state = String(st.state || 'idle');
    const seq = Number(st.seq || 0);
    if (seq > 0 && seq < lastSeq) return;
    if (seq > 0 && seq === lastSeq && state === 'running' && lastFinishedSeq >= seq) return;
    if (seq > lastSeq) lastSeq = seq;

    lastState = st;
    running = state === 'running';
    syncUiState(st);
    if (fromInit) {
      if (seq > 0 && state !== 'running') {
        lastFinishedSeq = Math.max(lastFinishedSeq, seq);
      }
      return;
    }
    if (state === 'running' || seq <= 0 || seq <= lastFinishedSeq) return;
    lastFinishedSeq = seq;
    if (state === 'done') {
      showToast(`已封装 MKV -> ${st.output_name || st.output_path}`, 'ok');
      if (!activeJob || String(activeJob.id) === String(st.job_id || '')) {
        modal.hidden = true;
        activeJob = null;
      }
    } else if (state === 'cancelled') {
      showToast('已取消 MKV 封装', 'warn');
    } else if (state === 'error') {
      showToast(st.error || st.message || 'MKV 封装失败', 'error');
    }
  }

  return {
    open(job) {
      activeJob = job;
      titleEl.textContent = job.video_name || job.id;
      const hasTr = Boolean(job.archive_has_translation);
      const langLabel = job.target_lang || '简体中文';
      const btnZh = segEl.querySelector('[data-mode="zh"]');
      const btnBi = segEl.querySelector('[data-mode="bilingual"]');
      const btnDual = segEl.querySelector('[data-mode="dual"]');
      if (btnZh) {
        btnZh.textContent = langLabel;
        btnZh.disabled = !hasTr;
      }
      if (btnBi) btnBi.disabled = !hasTr;
      if (btnDual) btnDual.disabled = !hasTr;
      noTrHintEl.hidden = hasTr;
      const defaultMode = hasTr
        ? (job.mode === 'bilingual' ? 'bilingual' : (job.mode === 'ja_only' ? 'ja_only' : 'zh'))
        : 'ja_only';
      setMode(defaultMode);
      outDirInput.value = '';
      syncUiState(lastState);
      promoteModalToTop(modal);
      modal.hidden = false;
    },
    handleMuxState,
  };
}

export function initDegradedModal() {
  const modal = byId('degraded-modal');
  const btnClose = byId('btn-degraded-close');
  const btnCloseFooter = byId('btn-degraded-close-footer');
  const btnCopy = byId('btn-degraded-copy');
  const titleEl = byId('degraded-job-title');
  const listEl = byId('degraded-range-list');
  let copyText = '';
  let openSeq = 0;
  let returnFocusEl = null;

  function close() {
    openSeq += 1;
    modal.hidden = true;
    const target = returnFocusEl;
    returnFocusEl = null;
    if (target && target.isConnected && typeof target.focus === 'function') {
      target.focus();
    }
  }

  bindModalDismiss(modal, close, [btnClose, btnCloseFooter]);

  btnCopy.addEventListener('click', async () => {
    if (!copyText) return;
    try {
      await navigator.clipboard.writeText(copyText);
      showToast('已复制降级区间清单', 'ok');
    } catch {
      showToast('复制失败，请手动选中文本复制', 'warn');
    }
  });

  return {
    async open(job) {
      const triggerEl = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      const seq = (openSeq += 1);
      let ranges = [];
      try {
        const { data } = await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/subtitles`);
        if (seq !== openSeq) return;
        ranges = Array.isArray(data.asr_degraded_ranges) ? data.asr_degraded_ranges : [];
      } catch (err) {
        if (seq !== openSeq) return;
        showToast(err.message, 'error');
        return;
      }
      if (hasAnyOpenModal(modal)) {
        return;
      }
      returnFocusEl = triggerEl;
      titleEl.textContent = `《${job.video_name || job.id}》`;
      listEl.textContent = '';
      if (ranges.length === 0) {
        const li = document.createElement('li');
        li.textContent = '未在归档中找到降级区间明细。';
        listEl.appendChild(li);
        copyText = '';
        btnCopy.disabled = true;
      } else {
        for (const range of ranges) {
          const li = document.createElement('li');
          li.textContent = formatDegradedRangeLine(range);
          listEl.appendChild(li);
        }
        copyText = buildDegradedReportText(job, ranges);
        btnCopy.disabled = false;
      }
      promoteModalToTop(modal);
      modal.hidden = false;
      btnClose.focus();
    },
  };
}
