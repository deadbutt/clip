(() => {
  const el = id => document.getElementById(id);
  const view = el('worksView');
  const workId = new URLSearchParams(location.search).get('work');
  const listPage = new URLSearchParams(location.search).get('view') === 'works';
  const node = (tag, text, cls) => {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  };
  const clock = s => {
    const t = Math.floor(s), hours = Math.floor(t / 3600);
    return (hours ? hours + ':' : '') + String(Math.floor(t / 60) % 60).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0');
  };
  const asset = (id, name, version) => apiUrl('api/works/' + encodeURIComponent(id) + '/' + name) +
    (version ? '?v=' + encodeURIComponent(version) : '');
  async function read(url) {
    const response = await fetch(url, {cache:'no-store'});
    if (!response.ok) throw new Error(String(response.status));
    return response.json();
  }
  const message = text => { el('worksMessage').textContent = text; el('worksMessage').classList.toggle('is-hidden', !text); };
  function listCard(w) {
    const link = node('a', undefined, 'work-card');
    link.href = '?work=' + encodeURIComponent(w.id);
    const poster = node('div', undefined, 'work-poster');
    const play = node('span', '▶'); play.setAttribute('aria-hidden', 'true');
    poster.append(play);
    if (w.poster) {
      const image = node('img'); image.alt = ''; image.loading = 'lazy';
      image.onerror = () => image.remove(); image.src = asset(w.id, 'cover', w.version);
      poster.prepend(image);
    }
    const info = node('div', undefined, 'work-card-info');
    info.append(node('strong', w.title), node('small', [
      w.burned ? '已烧录' : '原片配校订字幕', w.cue_count + ' 条字幕',
      w.clip ? clock(w.clip[1] - w.clip[0]) + ' 选段' : '整片',
    ].join(' · ')));
    link.append(poster, info); return link;
  }
  async function list() {
    const {works} = await read(apiUrl('api/works'));
    el('worksList').replaceChildren(...works.map(listCard));
    message(works.length ? '' : '还没有校订作品。首次校对或翻译交付后，可以在这里播放。');
  }
  // These fields are optional (a work need not have a Bilibili draft or receipt).
  async function publishInfo(id) {
    try {
      const data = await read(asset(id, 'publish'));
      const status = {draft:'草稿',uploading:'上传中',submitted:'已向 B 站提交',failed:'投稿失败',interrupted:'投稿中断'}[data.status];
      const fields = [['状态', status], ['标题', data.title], ['简介', data.description], ['标签', Array.isArray(data.tags) ? data.tags.join('、') : data.tags], ['回执', data.bvid]];
      const populated = fields.filter(([,v]) => typeof v === 'string' && v.trim());
      if (!populated.length) return;
      for (const [k,v] of populated) el('workPublishInfo').append(node('dt', k), node('dd', v));
      if (/^BV[0-9a-z]+$/i.test(data.bvid || '')) {
        el('workBvid').href = 'https://www.bilibili.com/video/' + data.bvid;
        el('workBvid').classList.remove('is-hidden');
      }
      el('workPublish').classList.remove('is-hidden');
    } catch {} // The media preview works without the publishing service.
  }
  async function detail(id) {
    el('worksTitle').textContent = '校订预览';
    el('worksSummary').textContent = '';
    el('worksBack').classList.remove('is-hidden');
    const w = await read(asset(id, 'preview.json'));
    const player = el('reviewPlayer');
    const media = name => asset(id, name, w.version);
    const offset = !w.burned && w.clip ? w.clip[0] : 0;
    el('worksTitle').textContent = w.title || '校订预览';
    el('worksSummary').textContent = [
      w.burned ? '已烧录' : '原片配校订字幕',
      w.clip ? '原片 ' + clock(w.clip[0]) + ' 至 ' + clock(w.clip[1]) : '整片',
      w.rows.length + ' 条字幕',
    ].join(' · ');
    for (const [link, name] of [['reviewSrt','srt'],['reviewAss','reviewed.ass'],['reviewMp4','output.mp4']]) {
      el(link).href = media(name);
      el(link).download = (w.title || '校订版') + '.' + ({srt:'srt','reviewed.ass':'ass','output.mp4':'mp4'})[name];
    }
    el('reviewMp4').classList.toggle('is-hidden', !w.burned);
    if (w.poster) player.poster = media('cover');
    if (!w.burned) {
      const track = player.addTextTrack('subtitles', '校订字幕');
      track.mode = 'showing';
      for (const r of w.rows) {
        const label = (r.who ? '【' + r.who + '】' : '') + (r.zh ? r.zh + '\n' : '') + r.en;
        const cue = new VTTCue(r.start + offset, r.end + offset, label.replaceAll('&','&amp;').replaceAll('<','&lt;'));
        if (r.lane === 'top') cue.line = 0;
        track.addCue(cue);
      }
      if (w.clip) {
        player.onloadedmetadata = () => { player.currentTime = offset; };
        player.onseeking = () => {
          if (player.currentTime < offset) player.currentTime = offset;
          if (player.currentTime > w.clip[1]) player.currentTime = w.clip[1];
        };
        player.ontimeupdate = () => { if (player.currentTime >= w.clip[1] && !player.paused) player.pause(); };
        player.onplay = () => { if (player.currentTime >= w.clip[1]) player.currentTime = offset; };
      }
    }
    const fragment = document.createDocumentFragment();
    for (const r of w.rows) {
      const b = node('button', undefined, 'work-cue'); b.type = 'button';
      const text = node('span', (r.who ? '【' + r.who + '】' : '') + (r.zh || r.en));
      if (r.zh) text.append(node('small', r.en));
      b.append(node('time', clock(r.start)), text);
      b.onclick = () => { player.currentTime = offset + r.start; };
      fragment.append(b);
    }
    el('reviewRows').replaceChildren(fragment);
    el('workDetail').classList.remove('is-hidden');
    message('');
    player.onerror = () => message('视频没有加载成功。可以刷新重试，字幕仍可下载。');
    player.src = media(w.burned ? 'output.mp4' : 'media');
    publishInfo(id);
  }
  document.getElementById('openJobWork').addEventListener('click', event => {
    if (!event.ctrlKey && !event.metaKey && !confirmLeaveUnsavedChanges()) event.preventDefault();
  });
  if (workId || listPage) {
    setVisible(view);
    message('正在读取作品…');
    (workId ? detail(workId) : list()).catch(err => {
      message(err.message === '404' && workId ? '没有找到这个作品。可返回全部作品重新选择。' : '暂时无法读取成片库，请刷新重试。');
    });
  }
})();
