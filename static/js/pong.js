/* Pong on DREAM's RGB shield (dream_sensors.ino): steer the left, cyan paddle from her pages.
   P starts or stops a game. While it's on: Up/Down arrows or W/S, or a gamepad's d-pad / left stick.
   The board plays your paddle itself again after 15 s without a key. */
(() => {
  const STEP_MS = 110;          // held key / stick: one paddle step this often
  const POLL_MS = 2500;         // how often we ask whether Pong is on
  let on = false, lastSent = 0;

  function send(cmd) {
    fetch('/api/sensor/command', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ cmd }),
    }).catch(() => {});
  }

  function step(dir) {
    const now = Date.now();
    if (now - lastSent < STEP_MS) return;
    lastSent = now;
    send(dir < 0 ? 'PONG UP' : 'PONG DOWN');
  }

  function render(p) {
    const el = document.getElementById('ss-pong');
    if (!el) return;
    el.textContent = p ? `${p.player ? 'YOU' : 'AUTO'}  ${p.you} : ${p.dream}` : 'OFF  (P to play)';
  }

  async function poll() {
    try {
      const r = await fetch('/api/sensors');
      const s = (await r.json()).status || {};
      on = s.rgb === 'PONG';
      render(on ? s.pong || { player: false, you: 0, dream: 0 } : null);
    } catch (e) { /* app.py restarting */ }
  }

  const UP = ['ArrowUp', 'KeyW'], DOWN = ['ArrowDown', 'KeyS'];
  window.addEventListener('keydown', e => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.isContentEditable;
    if (typing || e.ctrlKey || e.altKey || e.metaKey) return;
    if (e.code === 'KeyP' && !e.repeat) {
      send(on ? 'PONG STOP' : 'RGB PONG');
      on = !on;
      render(on ? { player: false, you: 0, dream: 0 } : null);
      return;
    }
    if (!on) return;
    const dir = UP.includes(e.code) ? -1 : DOWN.includes(e.code) ? 1 : 0;
    if (!dir) return;
    e.preventDefault();          // no page scrolling while you play
    if (!e.repeat) lastSent = 0; // a fresh press always goes through
    step(dir);
  });

  function pad() {
    if (on && navigator.getGamepads) {
      for (const gp of navigator.getGamepads()) {
        if (!gp) continue;
        const y = gp.axes[1] || 0;
        const dir = (gp.buttons[12] && gp.buttons[12].pressed) || y < -0.5 ? -1
                  : (gp.buttons[13] && gp.buttons[13].pressed) || y > 0.5 ? 1 : 0;
        if (dir) { step(dir); break; }
      }
    }
    requestAnimationFrame(pad);
  }

  poll();
  setInterval(poll, POLL_MS);
  requestAnimationFrame(pad);
})();
