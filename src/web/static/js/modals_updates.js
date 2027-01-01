// Software update, ASR model update, and What's New modal controllers.

import { appendLogLine, byId, renderReleaseNotesMarkdown, showToast } from './dom.js';
import { requestJson } from './api.js';
import { hasInflightJobs } from './jobs.js';
import { refreshModelRequirements, syncModelUpdatePanel } from './settings.js';
import { bindModalDismiss, hasAnyOpenModal, promoteModalToTop } from './modals_jobs.js';

function renderErrorDetails(detailsId, textId, detailText) {
  const detailsEl = byId(detailsId);
  const textEl = byId(textId);
  if (!detailsEl || !textEl) return;
  const cleaned = String(detailText || '').trim();
  if (!cleaned) {
    detailsEl.hidden = true;
    detailsEl.open = false;
    textEl.textContent = '';
    return;
  }
  if (textEl.textContent !== cleaned) {
    detailsEl.open = false;
    textEl.textContent = cleaned;
  }
  detailsEl.hidden = false;
}

export function createUpdatesController({ jobsState, getAppVersion }) {
  let latestUpdateStatus = null;
  let latestModelUpdateStatus = null;
  let latestWhatsNewReleaseUrl = '';
  let whatsNewDismissedVersion = '';

  function syncUpdateCheckButtonState() {
    const btnCheck = byId('btn-update-check');
    if (!btnCheck) return;
    const st = latestUpdateStatus;
    btnCheck.disabled = Boolean(st && (st.state === 'downloading' || st.state === 'checking'));
  }

  function syncModelCheckButtonState() {
    const btnModelCheck = byId('btn-model-check');
    if (!btnModelCheck) return;
    const st = latestModelUpdateStatus;
    const isBusy = Boolean(st && (st.state === 'downloading' || st.state === 'verifying'));
    btnModelCheck.disabled = Boolean(
      st && (isBusy || st.state === 'checking' || st.is_custom)
    );
  }

  function renderVersionTrigger() {
    const trigger = byId('btn-update-trigger');
    if (!trigger) return;
    const curVer = (latestUpdateStatus && latestUpdateStatus.current_version) || getAppVersion() || '--';
    if (latestUpdateStatus && latestUpdateStatus.update_available && latestUpdateStatus.latest_version) {
      trigger.textContent = `v${curVer} · ↑ v${latestUpdateStatus.latest_version}`;
      trigger.classList.add('has-update');
      return;
    }
    if (latestModelUpdateStatus && latestModelUpdateStatus.show_sidebar_notice) {
      trigger.textContent = `v${curVer} · 模型可更新`;
      trigger.classList.add('has-update');
      return;
    }
    trigger.textContent = `v${curVer}`;
    trigger.classList.remove('has-update');
  }

  function renderWhatsNewModal(whatsNew) {
    const modal = byId('whats-new-modal');
    const titleEl = byId('whats-new-title');
    const subEl = byId('whats-new-subtitle');
    const notesEl = byId('whats-new-notes');
    const btnRelease = byId('btn-whats-new-release');
    if (!modal || !titleEl || !subEl || !notesEl || !btnRelease) return;

    if (!whatsNew || !whatsNew.show || !whatsNew.notes) {
      modal.hidden = true;
      return;
    }
    const ver = String(whatsNew.version || getAppVersion() || '').trim();
    if (ver && whatsNewDismissedVersion === ver) {
      modal.hidden = true;
      return;
    }
    if (modal.hidden && hasAnyOpenModal(modal)) {
      return;
    }
    const prev = String(whatsNew.previous_version || '').trim();
    if (prev && ver) {
      titleEl.textContent = `已成功更新至 v${ver}`;
      subEl.textContent = `v${prev} → v${ver}`;
      subEl.hidden = false;
    } else {
      titleEl.textContent = ver ? `v${ver} 更新内容` : '版本更新内容';
      subEl.textContent = '';
      subEl.hidden = true;
    }
    renderReleaseNotesMarkdown(notesEl, whatsNew.notes);
    latestWhatsNewReleaseUrl = String(whatsNew.release_url || '').trim();
    btnRelease.hidden = !latestWhatsNewReleaseUrl;
    promoteModalToTop(modal);
    modal.hidden = false;
  }

  function renderUpdateStatus(status) {
    if (!status) return;
    latestUpdateStatus = status;
    const verInfo = byId('update-version-info');
    const statusText = byId('update-status-text');
    const progWrap = byId('update-progress-wrap');
    const progBar = byId('update-progress-bar');
    const notes = byId('update-notes');
    const autoCheck = byId('update-auto-check');
    const btnOpen = byId('btn-update-open');
    const btnCancel = byId('btn-update-cancel');
    const btnStart = byId('btn-update-start');

    const curVer = status.current_version || getAppVersion() || '--';
    if (status.update_available && status.latest_version) {
      verInfo.textContent = `当前版本：v${curVer}  →  最新版本：v${status.latest_version}`;
    } else {
      verInfo.textContent = `当前版本：v${curVer}`;
    }
    renderVersionTrigger();

    statusText.textContent = status.message || '';
    renderErrorDetails('update-error-details', 'update-error-detail-text', status.error_detail);
    autoCheck.checked = Boolean(status.auto_check_enabled);

    const isDownloading = status.state === 'downloading';
    progWrap.hidden = !isDownloading;
    if (isDownloading) {
      progBar.style.width = `${Math.max(0, Math.min(100, Number(status.progress || 0)))}%`;
    }

    const displayNotes = status.update_available
      ? (status.release_notes || '')
      : (status.current_release_notes || status.release_notes || '');
    const hasNotes = renderReleaseNotesMarkdown(notes, displayNotes);
    notes.hidden = !hasNotes;

    const releaseUrl = status.update_available
      ? (status.html_url || '')
      : (status.current_release_url || status.html_url || '');
    btnOpen.hidden = !releaseUrl;
    btnCancel.hidden = !isDownloading;
    btnStart.hidden = !status.update_available || isDownloading || Boolean(status.is_git_checkout);
    syncUpdateCheckButtonState();

    renderWhatsNewModal(status.whats_new);
  }

  function renderModelUpdateStatus(status) {
    if (!status) return;
    const prevBusy = Boolean(
      latestModelUpdateStatus
      && (latestModelUpdateStatus.state === 'downloading' || latestModelUpdateStatus.state === 'verifying')
    );
    latestModelUpdateStatus = status;

    const activeInfo = byId('model-update-active-info');
    const statusText = byId('model-update-status-text');
    const progWrap = byId('model-update-progress-wrap');
    const progBar = byId('model-update-progress-bar');
    const btnStart = byId('btn-model-start');
    const btnCancel = byId('btn-model-cancel');

    const isBusy = status.state === 'downloading' || status.state === 'verifying';
    if (activeInfo) {
      activeInfo.textContent = status.active_summary || '当前：本地权重';
    }
    if (statusText) {
      statusText.textContent = status.message || '尚未检查更新';
    }
    renderErrorDetails('model-update-error-details', 'model-update-error-detail-text', status.error_detail);
    if (progWrap && progBar) {
      progWrap.hidden = !isBusy;
      if (isBusy) {
        progBar.style.width = `${Math.max(0, Math.min(100, Number(status.progress || 0)))}%`;
      }
    }
    syncModelCheckButtonState();
    if (btnCancel) {
      btnCancel.hidden = status.state !== 'downloading';
    }
    if (btnStart) {
      btnStart.hidden = isBusy || !status.can_update || Boolean(status.is_custom);
    }

    syncModelUpdatePanel(status);
    renderVersionTrigger();

    if (prevBusy && status.state === 'up_to_date') {
      showToast(status.message || '语音识别模型已更新，下次任务自动生效', 'ok');
      refreshModelRequirements(false);
    } else if (prevBusy && status.state === 'error' && status.message) {
      showToast(status.message, 'error');
    }
  }

  function initWhatsNewModal() {
    const modal = byId('whats-new-modal');
    const btnClose = byId('btn-whats-new-close');
    const btnOk = byId('btn-whats-new-ok');
    const btnRelease = byId('btn-whats-new-release');
    if (!modal) return;

    const dismissAndAcknowledge = () => {
      if (modal.hidden) return;
      const ver = String(latestUpdateStatus?.whats_new?.version || getAppVersion() || '').trim();
      if (ver) whatsNewDismissedVersion = ver;
      modal.hidden = true;
      requestJson('/api/update/acknowledge-notes', { method: 'POST' })
        .then(({ data }) => {
          if (data) renderUpdateStatus(data);
        })
        .catch(() => {
          // Ignore network errors while dismissing locally
        });
    };

    bindModalDismiss(modal, dismissAndAcknowledge, [btnClose, btnOk]);

    window.addEventListener('focus', () => {
      if (modal.hidden) return;
      requestJson('/api/update/status', { noCoalesce: true })
        .then(({ data }) => {
          if (data) renderUpdateStatus(data);
        })
        .catch(() => {
          // Ignore transient focus sync errors
        });
    });

    if (btnRelease) {
      btnRelease.addEventListener('click', () => {
        if (latestWhatsNewReleaseUrl) {
          window.open(latestWhatsNewReleaseUrl, '_blank', 'noopener');
        }
      });
    }
  }

  function initUpdateModal() {
    const modal = byId('update-modal');
    const trigger = byId('btn-update-trigger');
    const btnClose = byId('btn-update-close');
    const btnCheck = byId('btn-update-check');
    const btnOpen = byId('btn-update-open');
    const btnCancel = byId('btn-update-cancel');
    const btnStart = byId('btn-update-start');
    const autoCheck = byId('update-auto-check');

    const btnModelCheck = byId('btn-model-check');
    const btnModelStart = byId('btn-model-start');
    const btnModelCancel = byId('btn-model-cancel');
    const btnSidebarModelUpdate = byId('btn-sidebar-model-update');
    const btnSidebarModelCancel = byId('btn-sidebar-model-cancel');
    const btnSidebarModelDismiss = byId('btn-sidebar-model-dismiss');

    async function triggerModelUpdateStart() {
      btnModelStart.disabled = true;
      btnSidebarModelUpdate.disabled = true;
      try {
        const { data } = await requestJson('/api/model-update/start', { method: 'POST' });
        renderModelUpdateStatus(data);
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btnModelStart.disabled = false;
        btnSidebarModelUpdate.disabled = false;
      }
    }

    async function triggerModelUpdateCancel() {
      btnModelCancel.disabled = true;
      btnSidebarModelCancel.disabled = true;
      try {
        const { data } = await requestJson('/api/model-update/cancel', { method: 'POST' });
        renderModelUpdateStatus(data);
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btnModelCancel.disabled = false;
        btnSidebarModelCancel.disabled = false;
      }
    }

    trigger.addEventListener('click', async () => {
      promoteModalToTop(modal);
      modal.hidden = false;
      const blockedHint = byId('update-blocked-hint');
      if (blockedHint) blockedHint.hidden = !hasInflightJobs(jobsState);
      try {
        const [{ data: appData }, { data: modelData }] = await Promise.all([
          requestJson('/api/update/status', { noCoalesce: true }),
          requestJson('/api/model-update/status', { noCoalesce: true }),
        ]);
        renderUpdateStatus(appData);
        renderModelUpdateStatus(modelData);
      } catch (err) {
        showToast(err.message, 'error');
      }
    });

    bindModalDismiss(modal, () => { modal.hidden = true; }, [btnClose]);

    btnCheck.addEventListener('click', async () => {
      btnCheck.disabled = true;
      try {
        const { data } = await requestJson('/api/update/check', { method: 'POST' });
        renderUpdateStatus(data);
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        syncUpdateCheckButtonState();
      }
    });

    btnOpen.addEventListener('click', () => {
      const targetUrl = latestUpdateStatus?.update_available
        ? latestUpdateStatus?.html_url
        : (latestUpdateStatus?.current_release_url || latestUpdateStatus?.html_url);
      if (targetUrl) {
        window.open(targetUrl, '_blank', 'noopener');
      }
    });

    btnStart.addEventListener('click', async () => {
      btnStart.disabled = true;
      try {
        const { data } = await requestJson('/api/update/start', { method: 'POST' });
        renderUpdateStatus(data);
        appendLogLine('已开始下载新版本安装包...', 'info');
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btnStart.disabled = false;
      }
    });

    btnCancel.addEventListener('click', async () => {
      btnCancel.disabled = true;
      try {
        const { data } = await requestJson('/api/update/cancel', { method: 'POST' });
        renderUpdateStatus(data);
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btnCancel.disabled = false;
      }
    });

    autoCheck.addEventListener('change', async () => {
      autoCheck.disabled = true;
      try {
        const { data } = await requestJson('/api/update/auto-check', {
          method: 'POST',
          body: { enabled: autoCheck.checked },
        });
        renderUpdateStatus(data);
      } catch (err) {
        autoCheck.checked = !autoCheck.checked;
        showToast(err.message, 'error');
      } finally {
        autoCheck.disabled = false;
      }
    });

    btnModelCheck.addEventListener('click', async () => {
      btnModelCheck.disabled = true;
      try {
        const { data } = await requestJson('/api/model-update/check', { method: 'POST' });
        renderModelUpdateStatus(data);
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        syncModelCheckButtonState();
      }
    });

    btnModelStart.addEventListener('click', triggerModelUpdateStart);
    btnModelCancel.addEventListener('click', triggerModelUpdateCancel);
    btnSidebarModelUpdate.addEventListener('click', triggerModelUpdateStart);
    btnSidebarModelCancel.addEventListener('click', triggerModelUpdateCancel);
    btnSidebarModelDismiss.addEventListener('click', async () => {
      btnSidebarModelDismiss.disabled = true;
      try {
        const { data } = await requestJson('/api/model-update/dismiss', { method: 'POST' });
        renderModelUpdateStatus(data);
      } catch (err) {
        showToast(err.message, 'error');
      } finally {
        btnSidebarModelDismiss.disabled = false;
      }
    });
  }

  return {
    init() {
      initUpdateModal();
      initWhatsNewModal();
    },
    renderVersionTrigger,
    renderUpdateStatus,
    renderModelUpdateStatus,
  };
}
