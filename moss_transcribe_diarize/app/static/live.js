(() => {
  'use strict';
  const { apiUrl, escapeHtml: esc } = window.MtdWorkbenchUtils;
  const $ = (id) => document.getElementById(id);
  let busy = false;
  let refreshing = false;
  const labels = {
    idle: '未检查', online: '正在直播', offline: '未开播', unavailable: '引擎未安装',
    recording: '录制中', stopping: '正在保存', completed: '录制已保存', error: '操作失败',
  };

  async function request(path, method = 'GET', payload) {
    const response = await fetch(apiUrl(path), {
      method,
      cache: 'no-store',
      ...(payload ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) } : {}),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || '直播操作失败');
    return data;
  }

  function message(text, error = false) {
    $('liveMessage').textContent = text;
    $('liveMessage').className = error ? 'error' : 'meta';
  }

  async function refresh() {
    if (refreshing) return;
    refreshing = true;
    try {
      const data = await request('/api/live/sessions');
      $('liveSessions').innerHTML = data.sessions.length ? data.sessions.map((item) => {
        const recording = ['recording', 'stopping'].includes(item.status);
        return `<article class="panel live-card">
          <div class="live-card-head"><div><h3>${esc(item.title || item.platform + '直播间')}</h3><span class="live-url">${esc(item.url)}</span></div><span class="live-status ${esc(item.status)}">${esc(labels[item.status] || item.status)}</span></div>
            ${item.error ? `<div class="error">${esc(item.error)}</div>` : ''}
            ${item.recording_path ? `<div class="live-file">录制文件：${esc(item.recording_path)}</div>` : ''}
            <div class="live-card-actions">
              <a class="ghost small" href="${esc(item.url)}" target="_blank" rel="noopener noreferrer">打开原直播间</a>
              <button class="ghost small" data-live-action="resolve" data-id="${esc(item.id)}" ${recording ? 'disabled' : ''}>检查直播</button>
              <button class="ghost small" data-live-action="${recording ? 'stop' : 'record'}" data-id="${esc(item.id)}" ${item.status === 'stopping' ? 'disabled' : ''}>${recording ? '停止录制' : '开始录制'}</button>
              ${item.recording_path && !recording ? `<button class="ghost small" data-live-action="transcribe" data-id="${esc(item.id)}">转录录制视频</button>` : ''}
              <button class="ghost small" data-live-action="delete" data-id="${esc(item.id)}" ${recording ? 'disabled' : ''}>移除直播间</button>
            </div>
        </article>`;
      }).join('') : '<div class="panel live-empty"><h3>还没有直播间</h3><p class="meta">添加主播的直播链接，从观看或录制开始。</p></div>';
    } finally { refreshing = false; }
  }

  $('openLive').addEventListener('click', async () => {
    if (!confirmLeaveUnsavedChanges()) return;
    stopPreviewPlayback();
    setVisible($('liveView'));
    try {
      const data = await request('/api/live/platforms');
      $('livePlatforms').textContent = '平台适配：' + data.platforms.join(' · ');
      await refresh();
    } catch (error) { message(error.message, true); }
  });

  $('liveRefresh').addEventListener('click', () => refresh().catch((error) => message(error.message, true)));
  $('liveAdd').addEventListener('click', async () => {
    if (busy) return;
    busy = true; $('liveAdd').disabled = true; message('正在添加并检查直播…');
    try {
      await request('/api/live/sessions', 'POST', { url: $('liveUrl').value, quality: $('liveQuality').value });
      $('liveUrl').value = ''; message('直播间已添加'); await refresh();
    } catch (error) { message(error.message, true); }
    finally { busy = false; $('liveAdd').disabled = false; }
  });

  $('liveSessions').addEventListener('click', async (event) => {
    const button = event.target.closest('[data-live-action]');
    if (!button || busy) return;
    busy = true; button.disabled = true;
    const { id, liveAction: action } = button.dataset;
    try {
      const result = action === 'transcribe'
        ? await request(`/api/live/recordings/${id}/transcribe`, 'POST')
        : await request(`/api/live/sessions/${id}${action === 'delete' ? '' : '/' + action}`, action === 'delete' ? 'DELETE' : 'POST');
      message(action === 'transcribe' ? `转录任务已创建：${result.id}` : '操作完成');
      await refresh();
    } catch (error) { message(error.message, true); }
    finally { busy = false; button.disabled = false; }
  });

  setInterval(() => {
    if (!$('liveView').classList.contains('is-hidden') && !busy) refresh().catch(() => {});
  }, 3000);
})();
