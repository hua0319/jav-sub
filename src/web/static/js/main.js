// Application entrypoint: file queue, job submission, SSE sync, and modal wiring.

import {
  appendLogLine,
  byId,
  initInputPasteContextMenu,
  initLogControls,
  initThemeToggle,
  showToast,
} from './dom.js';
import { connectEventStream, requestJson } from './api.js';
import {
  applyJobEvent,
  applyJobsSnapshot,
  createJobsState,
  renderGpuBanner,
  renderJobsView,
} from './jobs.js';
import {
  initSettingsController,
  saveFormPreferences,
  syncSegmentedModeUi,
} from './settings.js';
import {
  initConflictModal,
  initDegradedModal,
  initMuxModal,
  initReexportModal,
} from './modals_jobs.js';
import { createUpdatesController } from './modals_updates.js';
import { createStorageController } from './modals_storage.js';

const MAX_PENDING_VIDEO_PATHS = 2000;
const PREVIEW_LIST_LIMIT = 200;

const jobsState = createJobsState();
let pendingVideoPaths = [];
let pendingListExpanded = false;
let submittingJobs = false;
let appVersionText = '--';
let jobViewHandlers = {};

const AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.wma'];

function isSrtPath(p) {
  return String(p || '').trim().toLowerCase().endsWith('.srt');
}

function isAudioPath(p) {
  const low = String(p || '').trim().toLowerCase();
  return AUDIO_EXTENSIONS.some((ext) => low.endsWith(ext));
}

function renderPendingQueue() {
  const box = byId('pending-files-box');
  const countEl = byId('pending-files-count');
  const listEl = byId('pending-files-list');
  const btnSubmit = byId('btn-submit');

  btnSubmit.disabled = submittingJobs || pendingVideoPaths.length === 0;
  btnSubmit.textContent = submittingJobs
    ? '正在提交...'
    : (pendingVideoPaths.length > 0 ? `开始任务 (${pendingVideoPaths.length})` : '开始任务');

  if (pendingVideoPaths.length === 0) {
    pendingListExpanded = false;
    box.hidden = true;
    listEl.textContent = '';
    return;
  }
  if (pendingVideoPaths.length <= PREVIEW_LIST_LIMIT) {
    pendingListExpanded = false;
  }
  box.hidden = false;
  const hasNonVideo = pendingVideoPaths.some((p) => isSrtPath(p) || isAudioPath(p));
  countEl.textContent = hasNonVideo
    ? `待提交 ${pendingVideoPaths.length} 项`
    : `待提交 ${pendingVideoPaths.length} 个视频`;
  listEl.textContent = '';

  const visibleCount = pendingListExpanded
    ? pendingVideoPaths.length
    : Math.min(pendingVideoPaths.length, PREVIEW_LIST_LIMIT);
  const frag = document.createDocumentFragment();
  for (let idx = 0; idx < visibleCount; idx += 1) {
    const p = pendingVideoPaths[idx];
    const li = document.createElement('li');
    li.className = 'pending-item';
    li.title = p;

    const parts = p.split(/[\\/]/).filter(Boolean);
    const name = parts.pop() || p;
    const parent = parts.pop() || '';

    const textWrap = document.createElement('span');
    textWrap.className = 'pending-name-wrap';
    const nameEl = document.createElement('span');
    nameEl.className = 'pending-name';
    nameEl.textContent = name;
    textWrap.appendChild(nameEl);
    if (isSrtPath(p)) {
      const srtTag = document.createElement('span');
      srtTag.className = 'pending-ext-tag';
      srtTag.textContent = 'SRT';
      textWrap.appendChild(srtTag);
    } else if (isAudioPath(p)) {
      const audioTag = document.createElement('span');
      audioTag.className = 'pending-ext-tag';
      audioTag.textContent = '音频';
      textWrap.appendChild(audioTag);
    }
    if (parent) {
      const parentEl = document.createElement('span');
      parentEl.className = 'pending-parent';
      parentEl.textContent = parent;
      textWrap.appendChild(parentEl);
    }

    const rmBtn = document.createElement('button');
    rmBtn.type = 'button';
    rmBtn.className = 'pending-remove-btn';
    rmBtn.title = `移除 ${name}`;
    rmBtn.setAttribute('aria-label', `移除 ${name}`);
    rmBtn.textContent = '×';
    rmBtn.disabled = submittingJobs;
    rmBtn.addEventListener('click', () => {
      if (submittingJobs) return;
      pendingVideoPaths.splice(idx, 1);
      renderPendingQueue();
    });

    li.append(textWrap, rmBtn);
    frag.appendChild(li);
  }
  if (pendingVideoPaths.length > visibleCount) {
    const moreLi = document.createElement('li');
    moreLi.className = 'list-expand-row';
    const moreBtn = document.createElement('button');
    moreBtn.type = 'button';
    moreBtn.className = 'list-expand-btn';
    moreBtn.textContent = `展开其余 ${pendingVideoPaths.length - visibleCount} 项（提交时包含全部 ${pendingVideoPaths.length} 项）`;
    moreBtn.addEventListener('click', () => {
      pendingListExpanded = true;
      renderPendingQueue();
    });
    moreLi.appendChild(moreBtn);
    frag.appendChild(moreLi);
  }
  listEl.appendChild(frag);
}

function addVideoPaths(paths, { truncated = false, limit = MAX_PENDING_VIDEO_PATHS } = {}) {
  if (submittingJobs) {
    showToast('正在提交任务，请稍候再添加文件', 'info');
    return;
  }
  if (!Array.isArray(paths) || !paths.length) return;
  const effLimit = Math.max(1, Number(limit || MAX_PENDING_VIDEO_PATHS));
  const existing = new Set(pendingVideoPaths.map((p) => p.toLowerCase()));
  let added = 0;
  let addedNonVideo = 0;
  let hitCap = Boolean(truncated);
  for (const raw of paths) {
    const cleaned = String(raw || '').trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (existing.has(key)) continue;
    if (pendingVideoPaths.length >= effLimit) {
      hitCap = true;
      break;
    }
    existing.add(key);
    pendingVideoPaths.push(cleaned);
    added += 1;
    if (isSrtPath(cleaned) || isAudioPath(cleaned)) addedNonVideo += 1;
  }
  renderPendingQueue();
  if (hitCap) {
    showToast(
      `桌面端单次最多添加 ${effLimit} 个文件（已保留前 ${pendingVideoPaths.length} 个）；更大媒体库建议使用命令行 --recursive --on-exists skip`,
      'warn',
      6500
    );
  } else if (added > 0) {
    showToast(addedNonVideo > 0 ? `已添加 ${added} 个文件` : `已添加 ${added} 个视频文件`, 'ok');
  }
}

async function fetchFullJobsSnapshot({ force = false } = {}) {
  try {
    const { data, epoch, revision } = await requestJson('/api/jobs', { noCoalesce: Boolean(force) });
    const changed = applyJobsSnapshot(
      jobsState,
      data.jobs || [],
      epoch || data.epoch || 0,
      revision || data.revision || 0,
      Boolean(data.pausing)
    );
    if (changed || force) {
      renderJobsView(jobsState, () => fetchFullJobsSnapshot({ force: true }), jobViewHandlers);
    }
  } catch {
    // Will retry on next SSE or background poll
  }
}

function initFilePickerAndSubmit(settingsCtrl, conflictModal) {
  const dropZone = byId('drop-zone');
  const btnFolder = byId('btn-add-folder');
  const btnBrowseOutDir = byId('btn-browse-output-dir');
  const btnClearPending = byId('btn-clear-pending');
  const btnSubmit = byId('btn-submit');
  const modeSel = byId('r-mode');
  const outDirInput = byId('f-output-dir');
  let picking = false;

  const setPicking = (busy) => {
    picking = busy;
    const locked = busy || submittingJobs;
    dropZone.classList.toggle('picking', locked);
    dropZone.setAttribute('aria-busy', locked ? 'true' : 'false');
    btnFolder.disabled = locked;
    if (btnClearPending) btnClearPending.disabled = submittingJobs;
    if (btnBrowseOutDir) btnBrowseOutDir.disabled = locked;
  };

  window.__javSubHandleNativeDrop = async (rawPaths) => {
    dropZone.classList.remove('dragover');
    if (submittingJobs) {
      showToast('正在提交任务，请稍候再拖入文件', 'info');
      return;
    }
    if (!Array.isArray(rawPaths) || !rawPaths.length) return;
    try {
      const { data } = await requestJson('/api/resolve-dropped', {
        method: 'POST',
        body: { paths: rawPaths },
      });
      if (!(data.paths || []).length) {
        showToast('拖入的内容中没有支持的视频、音频或 SRT 文件', 'info');
      } else {
        addVideoPaths(data.paths, {
          truncated: Boolean(data.truncated),
          limit: Number(data.limit || MAX_PENDING_VIDEO_PATHS),
        });
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
  };

  dropZone.addEventListener('click', async () => {
    if (picking || submittingJobs) return;
    setPicking(true);
    try {
      const { data } = await requestJson('/api/pick-files', { method: 'POST' });
      addVideoPaths(data.paths || [], {
        truncated: Boolean(data.truncated),
        limit: Number(data.limit || MAX_PENDING_VIDEO_PATHS),
      });
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setPicking(false);
    }
  });

  dropZone.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault();
      dropZone.click();
    }
  });

  dropZone.addEventListener('dragover', (ev) => {
    ev.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
  });
  dropZone.addEventListener('drop', (ev) => {
    ev.preventDefault();
    dropZone.classList.remove('dragover');
    if (submittingJobs) {
      showToast('正在提交任务，请稍候再拖入文件', 'info');
      return;
    }
    if (window.pywebview) {
      // Desktop WebView2 handles file/folder paths via pywebview DOM drop hook.
      return;
    }
    const files = Array.from(ev.dataTransfer?.files || []);
    const paths = files.map((f) => f.path || '').filter(Boolean);
    if (!paths.length) {
      showToast('浏览器环境无法直接读取拖入文件的本机路径，请点击选择文件', 'warn');
      return;
    }
    addVideoPaths(paths);
  });

  if (btnBrowseOutDir) {
    btnBrowseOutDir.addEventListener('click', async () => {
      if (picking || submittingJobs) return;
      setPicking(true);
      try {
        const { data } = await requestJson('/api/pick-output-dir', { method: 'POST' });
        if (data && data.path) {
          outDirInput.value = data.path;
          saveFormPreferences();
        }
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        setPicking(false);
      }
    });
  }

  btnFolder.addEventListener('click', async () => {
    if (picking || submittingJobs) return;
    setPicking(true);
    try {
      const { data } = await requestJson('/api/pick-folder', { method: 'POST' });
      if (!(data.paths || []).length) {
        showToast('未在所选文件夹中找到支持的视频或音频文件', 'info');
      } else {
        addVideoPaths(data.paths, {
          truncated: Boolean(data.truncated),
          limit: Number(data.limit || MAX_PENDING_VIDEO_PATHS),
        });
      }
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      setPicking(false);
    }
  });

  btnClearPending.addEventListener('click', () => {
    if (submittingJobs) return;
    pendingVideoPaths = [];
    renderPendingQueue();
  });

  const segEl = byId('mode-segmented');
  if (segEl) {
    segEl.addEventListener('click', (ev) => {
      const btn = ev.target.closest('.seg-btn');
      if (!btn || !btn.dataset.mode) return;
      modeSel.value = btn.dataset.mode;
      syncSegmentedModeUi(modeSel.value);
      modeSel.dispatchEvent(new Event('change', { bubbles: true }));
    });
  }
  modeSel.addEventListener('change', () => {
    syncSegmentedModeUi(modeSel.value);
    saveFormPreferences();
  });
  outDirInput.addEventListener('change', saveFormPreferences);

  btnSubmit.addEventListener('click', async () => {
    if (submittingJobs || !pendingVideoPaths.length) return;
    const batchPaths = pendingVideoPaths.slice();
    const mode = modeSel.value;
    if (mode === 'ja_only' && batchPaths.some(isSrtPath)) {
      showToast('导入日文 SRT 仅支持翻译导出，请先切换为译文或双语模式', 'warn', 4500);
      return;
    }
    submittingJobs = true;
    setPicking(picking);
    renderPendingQueue();
    saveFormPreferences();
    const outDir = outDirInput.value.trim();
    try {
      await settingsCtrl.flushIfDirty();
      let onExists = 'rename';
      const { data: preflight } = await requestJson('/api/jobs/preflight', {
        method: 'POST',
        body: {
          video_paths: batchPaths,
          mode,
          output_dir: outDir,
        },
      });
      if (preflight && Number(preflight.existing_count || 0) > 0) {
        const chosen = await conflictModal.ask(preflight);
        if (!chosen) {
          return;
        }
        onExists = chosen;
      }
      const { data: created } = await requestJson('/api/jobs', {
        method: 'POST',
        body: {
          video_paths: batchPaths,
          mode,
          output_dir: outDir,
          max_workers: settingsCtrl.getMaxWorkers(),
          on_exists: onExists,
        },
      });
      pendingVideoPaths = [];
      const skippedCount = Number(created?.skipped_count || 0);
      const createdCount = Array.isArray(created?.ids) ? created.ids.length : 0;
      if (skippedCount > 0) {
        showToast(`已提交 ${createdCount} 个任务，跳过 ${skippedCount} 个已有字幕的文件`, 'ok');
      }
      await fetchFullJobsSnapshot({ force: true });
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      submittingJobs = false;
      setPicking(picking);
      renderPendingQueue();
    }
  });

  const btnRetryFailed = byId('btn-retry-failed');
  if (btnRetryFailed) {
    btnRetryFailed.addEventListener('click', async () => {
      btnRetryFailed.disabled = true;
      try {
        const { data } = await requestJson('/api/jobs/retry-failed', { method: 'POST' });
        const count = Number(data?.retried || 0);
        const skipped = Number(data?.skipped_count || 0);
        if (count > 0 && skipped > 0) {
          showToast(`已按原顺序重新排队 ${count} 个失败任务（跳过 ${skipped} 个冲突）`, 'warn', 4500);
        } else if (count > 0) {
          showToast(`已按原顺序重新排队 ${count} 个失败任务`, 'ok');
        } else if (skipped > 0) {
          showToast(`未重试任何任务（${skipped} 个失败任务存在输出路径冲突）`, 'warn', 4500);
        } else {
          showToast('当前没有可重试的失败任务', 'info');
        }
        await fetchFullJobsSnapshot({ force: true });
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        renderJobsView(jobsState, () => fetchFullJobsSnapshot({ force: true }), jobViewHandlers);
      }
    });
  }

  const btnTogglePause = byId('btn-toggle-pause-all');
  if (btnTogglePause) {
    btnTogglePause.addEventListener('click', async () => {
      const isResume = btnTogglePause.dataset.action === 'resume';
      btnTogglePause.disabled = true;
      try {
        const { data } = await requestJson(isResume ? '/api/jobs/resume-all' : '/api/jobs/pause-all', { method: 'POST' });
        if (data && data.message) {
          showToast(data.message, 'warn', 5000);
        }
        await fetchFullJobsSnapshot({ force: true });
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        renderJobsView(jobsState, () => fetchFullJobsSnapshot({ force: true }), jobViewHandlers);
      }
    });
  }

  const btnClearDone = byId('btn-clear-done');
  btnClearDone.addEventListener('click', async () => {
    try {
      await requestJson('/api/jobs', { method: 'DELETE' });
      await fetchFullJobsSnapshot({ force: true });
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
}

async function bootstrapApp() {
  initThemeToggle();
  initLogControls();
  initInputPasteContextMenu();
  const updatesCtrl = createUpdatesController({
    jobsState,
    getAppVersion: () => appVersionText,
  });
  updatesCtrl.init();
  const storageCtrl = createStorageController({ fetchFullJobsSnapshot });
  const conflictModal = initConflictModal();
  const reexportModal = initReexportModal(() => {
    fetchFullJobsSnapshot({ force: true }).catch(() => {});
  });
  const muxModal = initMuxModal();
  const degradedModal = initDegradedModal();

  const settingsCtrl = initSettingsController();
  jobViewHandlers = {
    onOpenSaveAs(job) {
      reexportModal.open(job);
    },
    onOpenMux(job) {
      muxModal.open(job);
    },
    onShowDegraded(job) {
      degradedModal.open(job);
    },
    async onRetranslate(job, mode) {
      try {
        await settingsCtrl.flushIfDirty();
        await requestJson(`/api/jobs/${encodeURIComponent(job.id)}/retranslate`, {
          method: 'POST',
          body: { mode: mode || '' },
        });
        showToast('已加入重新翻译队列（跳过语音识别）', 'ok');
        await fetchFullJobsSnapshot({ force: true });
      } catch (err) {
        showToast(err.message, 'error');
      }
    },
  };
  initFilePickerAndSubmit(settingsCtrl, conflictModal);

  try {
    const { data: cfg } = await requestJson('/api/config');
    appVersionText = cfg.version || '--';
    updatesCtrl.renderVersionTrigger();
    for (const item of cfg.recent_logs || []) {
      if (item.message) appendLogLine(item.message, item.level || 'info');
    }
  } catch (err) {
    appendLogLine(`读取初始配置失败: ${err.message}`, 'stage-error');
  }

  try {
    await settingsCtrl.loadInitial();
  } catch (err) {
    appendLogLine(`读取初始设置失败: ${err.message}`, 'stage-error');
  }
  await fetchFullJobsSnapshot({ force: true });

  const connDot = byId('conn-dot');
  const forceRefreshJobs = () => fetchFullJobsSnapshot({ force: true });
  connectEventStream({
    onConnectionChange(connected) {
      connDot.className = `conn-indicator ${connected ? 'connected' : 'disconnected'}`;
      connDot.title = connected ? '实时事件流已连接' : '实时事件流重连中...';
    },
    onEvent(ev) {
      if (ev.kind === 'init') {
        applyJobsSnapshot(jobsState, ev.jobs || [], ev.epoch || 0, ev.revision || 0, Boolean(ev.pausing));
        renderJobsView(jobsState, forceRefreshJobs, jobViewHandlers);
        renderGpuBanner(ev.gpu, forceRefreshJobs);
        if (ev.update) updatesCtrl.renderUpdateStatus(ev.update);
        if (ev.model_update) updatesCtrl.renderModelUpdateStatus(ev.model_update);
        if (ev.storage) storageCtrl.handleStorageState(ev.storage, { fromInit: true });
        if (ev.mux) muxModal.handleMuxState(ev.mux, { fromInit: true });
        return;
      }
      if (ev.kind === 'storage' && ev.storage) {
        storageCtrl.handleStorageState(ev.storage);
        return;
      }
      if (ev.kind === 'mux' && ev.mux) {
        muxModal.handleMuxState(ev.mux);
        return;
      }
      if (ev.kind === 'log' && ev.message) {
        appendLogLine(ev.message, ev.level || 'info');
        return;
      }
      if (ev.kind === 'gpu') {
        renderGpuBanner(ev.gpu, forceRefreshJobs);
        return;
      }
      if (ev.kind === 'update' && ev.update) {
        updatesCtrl.renderUpdateStatus(ev.update);
        return;
      }
      if (ev.kind === 'model_update' && ev.model_update) {
        updatesCtrl.renderModelUpdateStatus(ev.model_update);
        return;
      }
      if (ev.kind === 'job') {
        const outcome = applyJobEvent(jobsState, ev);
        if (outcome === 'updated') {
          renderJobsView(jobsState, forceRefreshJobs, jobViewHandlers);
        } else if (outcome === 'resync') {
          fetchFullJobsSnapshot({ force: true });
        }
      }
    },
  });

  // Low-frequency fallback sync (15s) keeps multiple tabs aligned even when idle.
  window.setInterval(() => fetchFullJobsSnapshot(), 15000);
}

bootstrapApp();
