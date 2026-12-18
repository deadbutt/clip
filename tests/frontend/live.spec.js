const { test, expect } = require('@playwright/test');
const { installApiFixture } = require('./fixtures');

test('recording controls create a transcription task after the recording is saved', async ({ page }) => {
  await installApiFixture(page);
  const room = { id: 'channel', title: '测试直播', url: 'https://live.bilibili.com/1', status: 'online' };
  const actions = [];
  await page.route('**/api/live/**', async (route) => {
    const path = new URL(route.request().url()).pathname;
    let result;
    switch (path) {
      case '/api/live/platforms':
        result = { platforms: ['哔哩哔哩'] };
        break;
      case '/api/live/sessions':
        result = { sessions: [room] };
        break;
      case '/api/live/sessions/channel/record':
        room.status = 'recording';
        room.recording_path = 'videos/live/channel.mkv';
        result = room;
        break;
      case '/api/live/sessions/channel/stop':
        room.status = 'completed';
        result = room;
        break;
      case '/api/live/recordings/channel/transcribe':
        result = { id: 'recorded-job' };
        break;
      default:
        return route.fulfill({ status: 404, json: { detail: 'Unknown route' } });
    }
    if (route.request().method() === 'POST') actions.push(path);
    await route.fulfill({ json: result });
  });

  await page.goto('/');
  await page.locator('#openLive').click();
  await expect(page.getByRole('link', { name: '打开原直播间' })).toHaveAttribute('href', room.url);
  await page.getByRole('button', { name: '开始录制' }).click();
  await expect(page.getByRole('button', { name: '转录录制视频' })).toHaveCount(0);
  await page.getByRole('button', { name: '停止录制' }).click();
  await page.getByRole('button', { name: '转录录制视频' }).click();
  await expect(page.locator('#liveMessage')).toContainText('转录任务已创建：recorded-job');
  expect(actions).toEqual([
    '/api/live/sessions/channel/record',
    '/api/live/sessions/channel/stop',
    '/api/live/recordings/channel/transcribe',
  ]);
});
