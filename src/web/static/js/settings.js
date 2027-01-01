// Sidebar proxy settings, translation backend settings, model readiness, and local UI memory.

import { byId, createModelCombobox, showToast } from './dom.js';
import { requestJson } from './api.js';

const UI_MEMORY_KEY = 'jav_sub.ui_prefs.v2';

const DEFAULT_TERM_MALE = '肉棒';
const DEFAULT_TERM_FEMALE = '小穴';
export const SPICY_STYLE_PROMPT =
  '按场景切换口吻：挑逗亲密时直白骚气（如“好爽”“再深点”这类成人字幕口语），不委婉不书面；羞耻、抗拒或被迫时保留真切的排斥、委屈与无助（如“别碰我”“快停下”），不硬译成迎合；高潮失神时短促急迫；日常剧情与访谈保持自然通顺，按人物关系拿捏亲疏。';

function normalizeStyleText(raw) {
  const text = String(raw || '').replace(/\r\n?/g, '\n').trim();
  if (!text) return '';
  return text
    .split('\n')
    .map((ln) => ln.trim())
    .filter(Boolean)
    .join(' ');
}

export function resolveStylePreset(styleText) {
  const norm = normalizeStyleText(styleText);
  if (!norm) return 'default';
  if (norm === SPICY_STYLE_PROMPT) return 'spicy';
  return 'custom';
}

export function isChineseTargetLang(targetLang) {
  const norm = String(targetLang || '').trim().toLowerCase();
  return ['中文', 'chinese', '简体', '繁體', '繁体', 'zh'].some((tok) => norm.includes(tok));
}

export function formatGlossaryForTextarea(raw) {
  const text = String(raw || '').trim();
  if (!text) return '';
  if (text.includes('\n')) return text;
  return text
    .split(/[,，;；]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .join('\n');
}

export function inspectGlossaryText(raw) {
  const normalized = String(raw || '').replace(/\r\n?/g, '\n');
  if (!normalized.trim()) return { count: 0, invalidLines: [] };
  const isMulti = normalized.includes('\n');
  const chunks = isMulti
    ? normalized.split('\n').map((s, idx) => ({ item: s.trim(), line: idx + 1 }))
    : normalized.trim().split(/[,，;；]+/).map((s) => ({ item: s.trim(), line: 1 }));
  const seen = new Set();
  const invalidLines = [];
  const explicitSepRe = /\s*(?:->|=>|→|=)\s*/;
  const fallbackSepRe = /\s*(?::|：|-)\s*/;
  for (const { item, line } of chunks) {
    if (!item || item.startsWith('#')) continue;
    const m = explicitSepRe.exec(item) || fallbackSepRe.exec(item);
    if (!m) {
      if (!invalidLines.includes(line)) invalidLines.push(line);
      continue;
    }
    const srcGroup = item.slice(0, m.index).trim();
    const dst = item.slice(m.index + m[0].length).trim();
    const sources = srcGroup.split(/\s*[/／]\s*/).map((s) => s.trim()).filter(Boolean);
    if (!dst || !sources.length) {
      if (!invalidLines.includes(line)) invalidLines.push(line);
      continue;
    }
    for (const src of sources) seen.add(src);
  }
  return { count: seen.size, invalidLines };
}

export function syncSegmentedModeUi(modeValue) {
  const seg = byId('mode-segmented');
  if (!seg || typeof seg.querySelectorAll !== 'function') return;
  for (const btn of seg.querySelectorAll('.seg-btn')) {
    const active = btn.dataset.mode === modeValue;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  }
}

export function syncSubtitleModeLabels(targetLang) {
  const modeSelect = byId('r-mode');
  if (!modeSelect) return;
  const lang = (targetLang || '简体中文').trim() || '简体中文';
  const optZh = modeSelect.querySelector('option[value="zh"]');
  const optBi = modeSelect.querySelector('option[value="bilingual"]');
  if (optZh) optZh.textContent = lang;
  if (optBi) optBi.textContent = `双语（日文 + ${lang}）`;
  const seg = byId('mode-segmented');
  if (seg && typeof seg.querySelector === 'function') {
    const segZh = seg.querySelector('[data-mode="zh"]');
    if (segZh) segZh.textContent = lang;
  }
}

function loadFormPreferences() {
  try {
    const raw = localStorage.getItem(UI_MEMORY_KEY);
    if (!raw) return;
    const prefs = JSON.parse(raw);
    const modeEl = byId('r-mode');
    const outDirEl = byId('f-output-dir');
    if (modeEl && ['zh', 'bilingual', 'ja_only'].includes(prefs.mode)) {
      modeEl.value = prefs.mode;
      syncSegmentedModeUi(prefs.mode);
    }
    if (outDirEl && typeof prefs.outputDir === 'string') {
      outDirEl.value = prefs.outputDir;
    }
  } catch {
    // Ignore storage access errors
  }
}

export function saveFormPreferences() {
  try {
    const modeEl = byId('r-mode');
    const outDirEl = byId('f-output-dir');
    localStorage.setItem(
      UI_MEMORY_KEY,
      JSON.stringify({
        mode: modeEl ? modeEl.value : 'zh',
        outputDir: outDirEl ? outDirEl.value.trim() : '',
      })
    );
  } catch {
    // Ignore storage access errors
  }
}

let readinessHasWarnings = false;
let latestSidebarModelUpdate = null;
let modelUpdateSeq = 0;
let readinessReqSeq = 0;
let lastProbedCudaWarn = '';

function updateReadinessPanelVisibility() {
  const panel = byId('panel-model-requirements');
  const badge = byId('model-update-badge');
  const box = byId('sidebar-model-update');
  const textEl = byId('sidebar-model-update-text');
  const progWrap = byId('sidebar-model-progress-wrap');
  const progBar = byId('sidebar-model-progress-bar');
  const btnUpdate = byId('btn-sidebar-model-update');
  const btnCancel = byId('btn-sidebar-model-cancel');
  const btnDismiss = byId('btn-sidebar-model-dismiss');
  if (!panel) return;

  const st = latestSidebarModelUpdate;
  const isBusy = Boolean(st && (st.state === 'downloading' || st.state === 'verifying'));
  const showModel = Boolean(st && (isBusy || st.show_sidebar_notice));

  if (badge) {
    badge.hidden = !showModel;
    badge.textContent = isBusy ? (st.state === 'verifying' ? '校验中' : '更新中') : '模型可更新';
  }
  if (box) {
    box.hidden = !showModel;
  }
  if (showModel && st) {
    if (textEl) {
      textEl.textContent = isBusy
        ? (st.message || '正在更新语音识别模型...')
        : (st.notice_summary || st.message || '语音识别模型有新版本可用，当前旧版仍可正常使用。');
    }
    if (progWrap && progBar) {
      progWrap.hidden = !isBusy;
      if (isBusy) {
        progBar.style.width = `${Math.max(0, Math.min(100, Number(st.progress || 0)))}%`;
      }
    }
    if (btnUpdate) btnUpdate.hidden = isBusy || !st.can_update;
    if (btnCancel) btnCancel.hidden = st.state !== 'downloading';
    if (btnDismiss) btnDismiss.hidden = isBusy;
  }

  panel.hidden = !readinessHasWarnings && !showModel;
}

export function syncModelUpdatePanel(modelUpdateState) {
  modelUpdateSeq += 1;
  latestSidebarModelUpdate = modelUpdateState || null;
  updateReadinessPanelVisibility();
}

export async function refreshModelRequirements(probeCuda = false) {
  const panel = byId('panel-model-requirements');
  const notice = byId('model-requirements-notice');
  if (!panel || !notice) return;
  const reqSeq = ++readinessReqSeq;
  const startSeq = modelUpdateSeq;
  try {
    const { data } = await requestJson(
      `/api/model-requirements?probe_cuda=${probeCuda ? 'true' : 'false'}`,
      { noCoalesce: true }
    );
    if (reqSeq !== readinessReqSeq) return;
    const missing = (data.items || []).filter((it) => !it.ready);
    let cudaWarn = '';
    if (data.cuda && data.cuda.checked) {
      cudaWarn = String(data.cuda.warning || '');
      lastProbedCudaWarn = cudaWarn;
    } else {
      cudaWarn = lastProbedCudaWarn;
    }
    notice.textContent = '';
    if (cudaWarn) {
      const warnDiv = document.createElement('div');
      warnDiv.className = 'readiness-warn';
      warnDiv.textContent = cudaWarn;
      notice.appendChild(warnDiv);
    }
    if (missing.length) {
      const infoDiv = document.createElement('div');
      const labels = missing.map((m) => `${m.label} (${m.size_hint})`).join('、');
      infoDiv.textContent = data.auto_download
        ? `首次运行相应阶段时将自动下载：${labels}`
        : `缺少本地组件（已关闭自动下载）：${labels}`;
      notice.appendChild(infoDiv);
    }
    readinessHasWarnings = Boolean(missing.length || cudaWarn);
    if (data.asr_model_update && modelUpdateSeq === startSeq) {
      latestSidebarModelUpdate = data.asr_model_update;
    }
    updateReadinessPanelVisibility();
  } catch {
    // Non-blocking readiness check
  }
}

export function initSettingsController() {
  const backendSel = byId('translation-backend');
  const openaiBox = byId('openai-backend-fields');
  const llamaBox = byId('llamacpp-backend-fields');
  const apiKeyInput = byId('api-key');
  const btnShowKey = byId('btn-show-key');
  const apiKeyPreview = byId('api-key-preview');
  const baseUrlInput = byId('api-base-url');
  const modelInput = byId('api-model');
  const modelList = byId('api-model-list');
  const modelPreview = byId('api-model-preview');
  const btnFetchModels = byId('btn-fetch-models');
  const workersInput = byId('t-translation-max-workers');
  const targetLangSel = byId('api-target-lang');
  const stylePresetSel = byId('api-style-preset');
  const btnToggleStyleTune = byId('btn-toggle-style-tune');
  const styleTuneDot = byId('style-tune-dot');
  const tunePanel = byId('translation-tune-panel');
  const styleInput = byId('api-translation-style');
  const btnResetStyle = byId('btn-reset-style');
  const termsField = byId('translation-terms-field');
  const termMaleInput = byId('api-term-male');
  const termFemaleInput = byId('api-term-female');
  const glossaryInput = byId('api-glossary');
  const glossaryHint = byId('glossary-status-hint');
  const btnSave = byId('btn-save-translation');
  const translationSummaryTag = byId('translation-summary-tag');
  const modeSel = byId('r-mode');
  const filterVocCheckbox = byId('filter-vocalisations');
  const stripPunctCheckbox = byId('strip-punctuation');
  const wrapLinesCheckbox = byId('wrap-lines');

  const cnMirrorEnabled = byId('cn-mirror-enabled');
  const proxyEnabled = byId('proxy-enabled');
  const proxyProto = byId('proxy-protocol');
  const proxyHost = byId('proxy-host');
  const proxyPort = byId('proxy-port');
  const proxyTag = byId('proxy-status-tag');
  const btnProxyTest = byId('btn-proxy-test');
  const proxyResult = byId('proxy-test-result');

  const combobox = createModelCombobox(modelInput, modelList);
  const dirtyFields = new Set();
  const savingSwitches = new Set();
  let testingProxy = false;
  let savingProxy = false;
  let proxyFieldsDirty = false;
  let savedProxy = { enabled: false, protocol: 'http', host: '', port: '' };
  let lastSavedBackend = 'llamacpp';
  let savingCnMirror = false;
  let tuneAutoOpened = false;

  function syncBackendVisibility() {
    const isApi = backendSel.value === 'openai';
    openaiBox.hidden = !isApi;
    llamaBox.hidden = isApi;
    syncTranslationSummary();
  }

  function syncDirtyUi() {
    const hasDirty = dirtyFields.size > 0;
    btnSave.classList.toggle('btn-save-dirty', hasDirty);
    btnSave.textContent = hasDirty ? '保存翻译设置（未保存）' : '保存翻译设置';
  }

  function syncTranslationSummary() {
    if (!translationSummaryTag) return;
    const filterOn = Boolean(filterVocCheckbox && filterVocCheckbox.checked);
    const stripOn = Boolean(stripPunctCheckbox && stripPunctCheckbox.checked);
    const wrapOff = Boolean(wrapLinesCheckbox && !wrapLinesCheckbox.checked);
    const flags = [];
    if (filterOn) flags.push('过滤');
    if (stripOn) flags.push('去标点');
    if (wrapOff) flags.push('不拆行');
    const suffix = flags.length ? ` · ${flags.join(' · ')}` : '';
    if (modeSel && modeSel.value === 'ja_only') {
      translationSummaryTag.textContent = flags.length ? `仅日文${suffix}` : '仅日文 · 已跳过';
      translationSummaryTag.dataset.on = flags.length ? 'on' : 'off';
      return;
    }
    const engineLabel = backendSel.value === 'openai' ? 'API' : '本地';
    const langMap = { '简体中文': '简中', '繁體中文': '繁中', English: 'EN' };
    const langShort = langMap[targetLangSel.value] || targetLangSel.value || '简中';
    translationSummaryTag.textContent = `${engineLabel} · ${langShort}${suffix}`;
    translationSummaryTag.dataset.on = 'on';
  }

  function updateProxyUiState() {
    const mirrorOn = Boolean(cnMirrorEnabled && cnMirrorEnabled.checked);
    const host = proxyHost.value.trim();
    const port = proxyPort.value.trim();
    const hasEndpoint = Boolean(host && port);
    const proxyBusy = testingProxy || savingProxy;
    const proxyActive = Boolean(savedProxy.enabled && savedProxy.host && savedProxy.port);
    proxyTag.dataset.on = proxyActive || mirrorOn ? 'on' : 'off';
    if (mirrorOn && proxyActive) {
      proxyTag.textContent = `国内镜像 · :${savedProxy.port}`;
      proxyTag.title = `已启用国内镜像加速与代理 ${savedProxy.protocol}://${savedProxy.host}:${savedProxy.port}`;
    } else if (proxyActive) {
      proxyTag.textContent = `${savedProxy.protocol} :${savedProxy.port}`;
      proxyTag.title = `${savedProxy.protocol}://${savedProxy.host}:${savedProxy.port}`;
    } else if (mirrorOn) {
      proxyTag.textContent = '国内镜像';
      proxyTag.title = '已启用国内镜像加速';
    } else {
      proxyTag.textContent = '未启用';
      proxyTag.title = '未启用国内镜像加速或网络代理';
    }
    proxyProto.disabled = proxyBusy;
    proxyHost.disabled = proxyBusy;
    proxyPort.disabled = proxyBusy;
    proxyEnabled.disabled = proxyBusy;
    btnProxyTest.disabled = proxyBusy || !hasEndpoint;
    if (!proxyBusy && proxyEnabled.checked && proxyFieldsDirty && !proxyResult.textContent) {
      proxyResult.textContent = '地址已修改，点击「测试连接」或重开代理以保存';
      proxyResult.className = 'test-feedback';
    }
  }

  function clearProxyTestFeedback() {
    proxyResult.textContent = '';
    proxyResult.className = 'test-feedback';
  }

  function setTunePanelOpen(open) {
    tunePanel.hidden = !open;
    btnToggleStyleTune.setAttribute('aria-expanded', open ? 'true' : 'false');
  }

  function syncStyleUi() {
    const isZh = isChineseTargetLang(targetLangSel.value);
    termsField.hidden = !isZh;
    const normStyle = normalizeStyleText(styleInput.value);
    const male = termMaleInput.value.trim();
    const female = termFemaleInput.value.trim();
    const hasGlossary = Boolean(glossaryInput.value.trim());
    const termsCustomized = isZh && (male !== DEFAULT_TERM_MALE || female !== DEFAULT_TERM_FEMALE);
    const styleCustomized = resolveStylePreset(normStyle) === 'custom';
    btnResetStyle.hidden = !(normStyle !== '' || termsCustomized);
    styleTuneDot.hidden = !(styleCustomized || termsCustomized || hasGlossary);
    if (glossaryHint) {
      const info = inspectGlossaryText(glossaryInput.value);
      if (info.invalidLines.length > 0) {
        const preview = info.invalidLines.slice(0, 3).join('、') + (info.invalidLines.length > 3 ? '…' : '');
        glossaryHint.textContent = info.count > 0
          ? `已识别 ${info.count} 条映射 · 第 ${preview} 行格式无效（请用 日文-译文）`
          : `第 ${preview} 行格式无效（请用 日文-译文）`;
        glossaryHint.classList.add('is-warn');
      } else if (info.count > 0) {
        glossaryHint.textContent = `已识别 ${info.count} 条映射（优先级高于默认部位译词）`;
        glossaryHint.classList.remove('is-warn');
      } else {
        glossaryHint.textContent = '优先级高于默认部位译词。';
        glossaryHint.classList.remove('is-warn');
      }
    }
  }

  const translationBindings = [
    { el: backendSel, key: 'TRANSLATION_BACKEND', load: (d) => d.translation_backend || 'llamacpp', read: (el) => el.value, afterLoad: syncBackendVisibility },
    { el: baseUrlInput, key: 'OPENAI_COMPATIBILITY_BASE_URL', load: (d) => d.base_url || 'https://openrouter.ai/api/v1' },
    { el: modelInput, key: 'LLM_MODEL_NAME', load: (d) => d.model || '', afterLoad: (d) => { modelInput.disabled = !d.has_api_key && !d.model; } },
    { el: workersInput, key: 'TRANSLATION_MAX_WORKERS', load: (d) => String(d.max_workers || 4), read: (el) => Math.max(1, Math.min(64, Number(el.value || 4))) },
    { el: targetLangSel, key: 'TARGET_LANG', load: (d) => d.target_lang || '简体中文', read: (el) => el.value, afterLoad: () => syncSubtitleModeLabels(targetLangSel.value) },
    { el: styleInput, key: 'TRANSLATION_STYLE', load: (d) => d.translation_style ?? '', afterLoad: () => { stylePresetSel.value = resolveStylePreset(styleInput.value); }, styleField: true },
    { el: termMaleInput, key: 'TRANSLATION_TERM_MALE', load: (d) => d.term_male ?? DEFAULT_TERM_MALE, styleField: true },
    { el: termFemaleInput, key: 'TRANSLATION_TERM_FEMALE', load: (d) => d.term_female ?? DEFAULT_TERM_FEMALE, styleField: true },
    { el: glossaryInput, key: 'TRANSLATION_CUSTOM_GLOSSARY', load: (d) => formatGlossaryForTextarea(d.custom_glossary ?? ''), styleField: true },
  ];

  for (const b of [{ el: apiKeyInput }, ...translationBindings]) {
    const markDirty = () => {
      dirtyFields.add(b.el.id);
      syncDirtyUi();
      if (b.styleField) {
        if (b.el === styleInput) stylePresetSel.value = resolveStylePreset(styleInput.value);
        syncStyleUi();
      }
    };
    b.el.addEventListener('input', markDirty);
    b.el.addEventListener('change', markDirty);
  }

  stylePresetSel.addEventListener('change', () => {
    const choice = stylePresetSel.value;
    if (choice === 'custom') {
      if (tunePanel.hidden) {
        tuneAutoOpened = true;
        setTunePanelOpen(true);
      }
      styleInput.focus();
      syncStyleUi();
      return;
    }
    styleInput.value = choice === 'spicy' ? SPICY_STYLE_PROMPT : '';
    if (tuneAutoOpened) {
      tuneAutoOpened = false;
      setTunePanelOpen(false);
    }
    dirtyFields.add('api-translation-style');
    syncStyleUi();
    syncDirtyUi();
  });

  btnToggleStyleTune.addEventListener('click', () => {
    tuneAutoOpened = false;
    setTunePanelOpen(tunePanel.hidden);
  });

  btnResetStyle.addEventListener('click', () => {
    styleInput.value = '';
    stylePresetSel.value = 'default';
    dirtyFields.add('api-translation-style');
    if (isChineseTargetLang(targetLangSel.value)) {
      termMaleInput.value = DEFAULT_TERM_MALE;
      termFemaleInput.value = DEFAULT_TERM_FEMALE;
      dirtyFields.add('api-term-male');
      dirtyFields.add('api-term-female');
    }
    syncStyleUi();
    syncDirtyUi();
  });

  backendSel.addEventListener('change', syncBackendVisibility);
  targetLangSel.addEventListener('change', () => {
    syncSubtitleModeLabels(targetLangSel.value);
    syncTranslationSummary();
    syncStyleUi();
  });
  if (modeSel) {
    modeSel.addEventListener('change', syncTranslationSummary);
  }

  const instantToggles = [
    {
      el: filterVocCheckbox,
      settingKey: 'SUBTITLE_FILTER_VOCALISATIONS',
      readResp: (d) => Boolean(d.filter_vocalisations),
      onMsg: '已开启纯喘息 / 语气词过滤',
      offMsg: '已关闭纯喘息 / 语气词过滤',
    },
    {
      el: stripPunctCheckbox,
      settingKey: 'SUBTITLE_STRIP_PUNCTUATION',
      readResp: (d) => Boolean(d.strip_punctuation),
      onMsg: '已开启去除标点符号',
      offMsg: '已关闭去除标点符号',
    },
    {
      el: wrapLinesCheckbox,
      settingKey: 'SUBTITLE_WRAP_LINES',
      readResp: (d) => d.wrap_lines !== false,
      onMsg: '已开启长字幕自动拆行',
      offMsg: '已关闭长字幕自动拆行',
    },
  ];

  for (const cfg of instantToggles) {
    if (!cfg.el) continue;
    cfg.el.addEventListener('change', async () => {
      const nextVal = Boolean(cfg.el.checked);
      savingSwitches.add(cfg.settingKey);
      cfg.el.disabled = true;
      try {
        const { data } = await requestJson('/api/settings', {
          method: 'POST',
          body: { [cfg.settingKey]: nextVal },
        });
        cfg.el.checked = cfg.readResp(data);
        syncTranslationSummary();
        showToast(cfg.el.checked ? cfg.onMsg : cfg.offMsg, 'ok');
      } catch (err) {
        cfg.el.checked = !nextVal;
        syncTranslationSummary();
        showToast(err.message, 'error');
      } finally {
        savingSwitches.delete(cfg.settingKey);
        cfg.el.disabled = false;
      }
    });
  }

  btnShowKey.addEventListener('click', () => {
    apiKeyInput.type = apiKeyInput.type === 'password' ? 'text' : 'password';
  });

  if (cnMirrorEnabled) {
    cnMirrorEnabled.addEventListener('change', async () => {
      const nextVal = Boolean(cnMirrorEnabled.checked);
      savingCnMirror = true;
      cnMirrorEnabled.disabled = true;
      clearProxyTestFeedback();
      try {
        const { data } = await requestJson('/api/settings', {
          method: 'POST',
          body: { CN_MIRROR_ENABLED: nextVal },
        });
        cnMirrorEnabled.checked = Boolean(data.cn_mirror_enabled);
        updateProxyUiState();
        showToast(cnMirrorEnabled.checked ? '国内镜像加速已开启' : '国内镜像加速已关闭', 'ok');
      } catch (err) {
        cnMirrorEnabled.checked = !nextVal;
        updateProxyUiState();
        showToast(err.message, 'error');
      } finally {
        savingCnMirror = false;
        cnMirrorEnabled.disabled = false;
      }
    });
  }

  for (const el of [proxyProto, proxyHost, proxyPort]) {
    const onProxyEdit = () => {
      proxyFieldsDirty = (
        proxyProto.value !== savedProxy.protocol
        || proxyHost.value.trim() !== savedProxy.host
        || proxyPort.value.trim() !== savedProxy.port
      );
      clearProxyTestFeedback();
      updateProxyUiState();
    };
    el.addEventListener('input', onProxyEdit);
    el.addEventListener('change', onProxyEdit);
  }

  proxyEnabled.addEventListener('change', async () => {
    clearProxyTestFeedback();
    if (proxyEnabled.checked && (!proxyHost.value.trim() || !proxyPort.value.trim())) {
      proxyEnabled.checked = false;
      updateProxyUiState();
      showToast('请先填写代理主机与端口后再开启代理开关', 'warn');
      return;
    }
    savingProxy = true;
    updateProxyUiState();
    try {
      const payload = proxyEnabled.checked
        ? {
            PROXY_ENABLED: true,
            PROXY_PROTOCOL: proxyProto.value,
            PROXY_HOST: proxyHost.value.trim(),
            PROXY_PORT: proxyPort.value.trim(),
          }
        : { PROXY_ENABLED: false };
      const { data } = await requestJson('/api/settings', { method: 'POST', body: payload });
      savedProxy = {
        enabled: Boolean(data.proxy_enabled),
        protocol: data.proxy_protocol || 'http',
        host: data.proxy_host || '',
        port: data.proxy_port || '',
      };
      proxyEnabled.checked = savedProxy.enabled;
      proxyFieldsDirty = false;
      showToast(savedProxy.enabled ? '网络代理已启用' : '网络代理已关闭', 'ok');
    } catch (err) {
      proxyEnabled.checked = !proxyEnabled.checked;
      showToast(err.message, 'error');
    } finally {
      savingProxy = false;
      updateProxyUiState();
    }
  });

  btnProxyTest.addEventListener('click', async () => {
    testingProxy = true;
    clearProxyTestFeedback();
    proxyResult.textContent = '正在测试...';
    updateProxyUiState();
    const proto = proxyProto.value;
    const host = proxyHost.value.trim();
    const port = proxyPort.value.trim();
    try {
      const { data } = await requestJson('/api/proxy/test', {
        method: 'POST',
        body: { protocol: proto, host, port },
      });
      if (data.ok) {
        savedProxy = { enabled: true, protocol: proto, host, port };
        proxyEnabled.checked = true;
        proxyFieldsDirty = false;
      }
      proxyResult.textContent = data.message;
      proxyResult.className = `test-feedback ${data.ok ? 'ok' : 'err'}`;
    } catch (err) {
      proxyResult.textContent = err.message;
      proxyResult.className = 'test-feedback err';
    } finally {
      testingProxy = false;
      updateProxyUiState();
    }
  });

  btnFetchModels.addEventListener('click', async () => {
    btnFetchModels.disabled = true;
    try {
      if (apiKeyInput.value.trim() || dirtyFields.has('api-base-url')) {
        const saveRes = await saveTranslationSettings(false);
        if (saveRes && saveRes.apiKeyCleared) {
          apiKeyInput.focus();
          return;
        }
      }
      const q = encodeURIComponent(baseUrlInput.value.trim());
      const { data } = await requestJson(`/api/models?base_url=${q}`, { noCoalesce: true });
      const models = data.models || [];
      combobox.setOptions(models);
      modelInput.disabled = false;
      modelInput.focus();
      showToast(`已获取 ${models.length} 个可用模型`, 'ok');
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnFetchModels.disabled = false;
    }
  });

  async function saveTranslationSettings(notify = true) {
    const payload = {};
    const submittedRaw = new Map();
    for (const b of translationBindings) {
      submittedRaw.set(b.el.id, b.el.value);
      payload[b.key] = b.read ? b.read(b.el) : b.el.value.trim();
    }
    const submittedKey = apiKeyInput.value;
    if (submittedKey.trim()) {
      payload.API_KEY = submittedKey.trim();
    }
    const prevBackend = lastSavedBackend;
    const { data } = await requestJson('/api/settings', { method: 'POST', body: payload });
    for (const b of translationBindings) {
      if (b.el.value === submittedRaw.get(b.el.id)) {
        dirtyFields.delete(b.el.id);
      }
    }
    if (apiKeyInput.value === submittedKey) {
      dirtyFields.delete(apiKeyInput.id);
      apiKeyInput.value = '';
    }
    const backendChanged = (data.translation_backend || 'llamacpp') !== prevBackend;
    applyLoadedSettings(data);
    await refreshModelRequirements(backendChanged);
    const apiKeyCleared = Boolean(data.api_key_cleared);
    if (apiKeyCleared) {
      showToast('API 地址来源已变更，已自动清除旧 API Key，请重新填写', 'warn', 5500);
    } else if (notify) {
      showToast('翻译设置已保存', 'ok');
    }
    return { apiKeyCleared };
  }

  btnSave.addEventListener('click', async () => {
    btnSave.disabled = true;
    try {
      await saveTranslationSettings(true);
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btnSave.disabled = false;
    }
  });

  function applyLoadedSettings(data) {
    lastSavedBackend = data.translation_backend || 'llamacpp';
    for (const b of translationBindings) {
      if (!dirtyFields.has(b.el.id)) {
        b.el.value = b.load(data);
        if (b.afterLoad) b.afterLoad(data);
      }
    }
    apiKeyPreview.textContent = data.has_api_key ? `当前已保存密钥：${data.api_key_preview}` : '尚未保存密钥';
    modelPreview.textContent = data.model ? `当前模型：${data.model}` : '';
    syncStyleUi();

    for (const cfg of instantToggles) {
      if (cfg.el && !savingSwitches.has(cfg.settingKey)) {
        cfg.el.checked = cfg.readResp(data);
      }
    }

    if (cnMirrorEnabled && !savingCnMirror) {
      cnMirrorEnabled.checked = Boolean(data.cn_mirror_enabled);
    }

    if (!testingProxy && !savingProxy) {
      savedProxy = {
        enabled: Boolean(data.proxy_enabled),
        protocol: data.proxy_protocol || 'http',
        host: data.proxy_host || '',
        port: data.proxy_port || '',
      };
      if (!proxyFieldsDirty) {
        proxyProto.value = savedProxy.protocol;
        if (savedProxy.host) proxyHost.value = savedProxy.host;
        if (savedProxy.port) proxyPort.value = savedProxy.port;
        proxyEnabled.checked = savedProxy.enabled;
      }
      updateProxyUiState();
    }
    syncTranslationSummary();
    syncDirtyUi();
  }

  return {
    async loadInitial() {
      loadFormPreferences();
      const { data } = await requestJson('/api/settings');
      applyLoadedSettings(data);
      void refreshModelRequirements(true);
    },
    async flushIfDirty() {
      if (dirtyFields.size > 0) {
        await saveTranslationSettings(false);
      }
    },
    getMaxWorkers() {
      return Math.max(1, Math.min(64, Number(workersInput.value || 4)));
    },
  };
}
