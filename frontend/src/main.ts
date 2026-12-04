import './style.css';
import { AppUI } from './ui/AppUI';

const root = document.getElementById('app');
if (root) {
  const boot = async () => {
    for (let attempt = 1; attempt <= 60; attempt++) {
      try {
        const probe = await fetch('/api/info');
        if (probe.ok) break;
      } catch {
        // backend still warming up
      }
      if (attempt === 60) {
        root.innerHTML = `
          <div style="padding:36px;color:#fecdd3;font-family:'OpenMono',monospace;">
            <h2>Не удалось подключиться к ядру DK NEURO</h2>
            <p style="margin-top:8px;color:#94a3b8;">Убедитесь, что сервер запущен: <code>/Users/dmitrikiselev/DK_SOFTWARE/NEURO/start.sh</code></p>
          </div>
        `;
        return;
      }
      root.innerHTML = `
        <div style="height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#03050a;color:#e2e8f0;font-family:'OpenMono',monospace;gap:12px;">
          <div style="font-size:15px;letter-spacing:0.08em;color:#38bdf8;">DK NEURO · ЗАГРУЗКА ЯДРА В GPU</div>
          <div style="font-size:12px;color:#94a3b8;">Инициализация весов Qwen3-30B-A3B (30.5B · 128 экспертов)... (${attempt}с)</div>
        </div>
      `;
      await new Promise((r) => setTimeout(r, 1000));
    }

    const ui = new AppUI(root);
    await ui.init();
  };
  boot().catch((err) => {
    console.error('Failed to initialize DK NEURO UI:', err);
  });
}
