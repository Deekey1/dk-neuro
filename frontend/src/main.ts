import './style.css';
import { installDomI18nObserver } from './i18n/i18n';
import { runtimeManager } from './runtime/runtimeManager';
import { AppUI } from './ui/AppUI';

installDomI18nObserver();

const root = document.getElementById('app');
if (root) {
  const boot = async () => {
    const isLocal =
      window.location.hostname === '127.0.0.1' ||
      window.location.hostname === 'localhost' ||
      window.location.hostname === '::1';

    if (isLocal) {
      root.innerHTML = `
        <div style="height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#03050a;color:#e2e8f0;font-family:'OpenMono',monospace;gap:10px;">
          <div style="font-size:15px;letter-spacing:0.08em;color:#38bdf8;">DK NEURO · ПОДКЛЮЧЕНИЕ К ЯДРУ</div>
          <div style="font-size:12px;color:#94a3b8;">Проверка локального сервера (127.0.0.1)...</div>
        </div>
      `;
    }

    await runtimeManager.autoDetectOnBoot();

    const ui = new AppUI(root);
    await ui.init();
  };
  boot().catch((err) => {
    console.error('Failed to initialize DK NEURO UI:', err);
    root.innerHTML = `
      <div style="padding:36px;color:#fecdd3;font-family:'OpenMono',monospace;background:#03050a;min-height:100vh;">
        <h2>Ошибка запуска DK NEURO</h2>
        <p style="margin-top:8px;color:#94a3b8;">${String(err)}</p>
      </div>
    `;
  });
}
