import { GameClient } from '/aigf/framework.js';

const canvas = document.getElementById('game-canvas');
const ctx = canvas.getContext('2d');
const scoreEl = document.getElementById('score');
const livesEl = document.getElementById('lives');
const waveEl = document.getElementById('wave');
const highScoreEl = document.getElementById('high_score');
const statusEl = document.getElementById('status');
const activeAgentEl = document.getElementById('active-agent');
const wsBadgeEl = document.getElementById('ws-badge');
const modeNoticeEl = document.getElementById('mode-notice');
const startBtn = document.getElementById('start-btn');
const pauseBtn = document.getElementById('pause-btn');
const resetBtn = document.getElementById('reset-btn');
const modeButtons = Array.from(document.querySelectorAll('.mode-btn'));

const TILE_SIZE = 40;
let width = 11;
let height = 11;

// Nord Palette
const NORD = {
    nord0: '#2e3440',
    nord1: '#3b4252',
    nord2: '#434c5e',
    nord3: '#4c566a',
    nord4: '#d8dee9',
    nord5: '#e5e9f0',
    nord6: '#eceff4',
    nord7: '#8fbcbb', // UFO dome
    nord8: '#88c0d0', // armored shield
    nord9: '#81a1c1',
    nord10: '#5e81ac', // armored body
    nord11: '#bf616a', // red (normal alien + enemy laser)
    nord12: '#d08770', // orange (diving warning + thruster)
    nord13: '#ebcb8b', // yellow (player laser + UFO)
    nord14: '#a3be8c', // green (player spaceship)
    nord15: '#b48ead', // purple (fast 1.5x alien)
};

canvas.width = width * TILE_SIZE;
canvas.height = height * TILE_SIZE;

const wsPort = Number(window.location.port) || 8765;
const client = new GameClient(wsPort);

// --- Human WebSocket Agent Client (latest-frame only, zero lag queue) ---
let currentMode = 'human';
let currentSimState = 'LOBBY';
let switchingToMode = null;
let humanWs = null;
let latestHumanState = null;

const keysHeld = {
    left: false,
    right: false,
    shoot: false,
};

function isHumanWsOpen() {
    return humanWs !== null && humanWs.readyState === WebSocket.OPEN;
}

function connectHumanWS() {
    if (humanWs !== null) return;
    const serverHost = window.location.hostname || 'localhost';
    const ws = new WebSocket(`ws://${serverHost}:${wsPort}/ws`);
    humanWs = ws;

    ws.onopen = () => {
        if (humanWs !== ws) {
            ws.close();
            return;
        }
        ws.send(JSON.stringify({
            client: 'agent',
            name: 'Human (Browser WS)',
            mode: 'human',
            source: 'browser_ui',
        }));
    };

    ws.onmessage = (event) => {
        if (humanWs !== ws) return;
        const msg = JSON.parse(event.data);
        if (msg.type === 'update' || msg.type === 'state') {
            // Overwrite previous state immediately so latency never queues stale frames
            latestHumanState = msg;
        } else if (msg.type === 'reset') {
            latestHumanState = null;
        }
    };

    ws.onclose = () => {
        if (humanWs === ws) {
            humanWs = null;
            latestHumanState = null;
        }
    };

    ws.onerror = () => {
        if (humanWs === ws) {
            ws.close();
        }
    };
}

function closeHumanWS() {
    if (humanWs !== null) {
        const ws = humanWs;
        humanWs = null;
        latestHumanState = null;
        if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
            ws.close();
        }
    }
}

function sendHumanAction(payload) {
    if (!isHumanWsOpen() || currentMode !== 'human' || currentSimState !== 'RUNNING') {
        return;
    }
    humanWs.send(JSON.stringify(payload));
}

function canHumanShootNow() {
    if (!latestHumanState || !Array.isArray(latestHumanState.valid_actions)) {
        return true;
    }
    return latestHumanState.valid_actions.some((a) => a.action === 'shoot');
}

function dispatchHeldKeys() {
    if (currentMode !== 'human' || currentSimState !== 'RUNNING' || !isHumanWsOpen()) {
        return;
    }
    if (keysHeld.left && !keysHeld.right) {
        sendHumanAction({ action: 'move', direction: 'WEST' });
    } else if (keysHeld.right && !keysHeld.left) {
        sendHumanAction({ action: 'move', direction: 'EAST' });
    }
    if (keysHeld.shoot && canHumanShootNow()) {
        sendHumanAction({ action: 'shoot' });
    }
}

setInterval(dispatchHeldKeys, 105);

window.addEventListener('keydown', (e) => {
    if (['Space', 'ArrowLeft', 'ArrowRight', 'ArrowUp'].includes(e.code)) {
        e.preventDefault();
    }

    if (e.code === 'ArrowLeft' || e.code === 'KeyA') {
        const wasHeld = keysHeld.left;
        keysHeld.left = true;
        if (!wasHeld && !e.repeat) {
            sendHumanAction({ action: 'move', direction: 'WEST' });
        }
    } else if (e.code === 'ArrowRight' || e.code === 'KeyD') {
        const wasHeld = keysHeld.right;
        keysHeld.right = true;
        if (!wasHeld && !e.repeat) {
            sendHumanAction({ action: 'move', direction: 'EAST' });
        }
    } else if (e.code === 'Space' || e.code === 'ArrowUp' || e.code === 'KeyW') {
        const wasHeld = keysHeld.shoot;
        keysHeld.shoot = true;
        if (!wasHeld && !e.repeat) {
            sendHumanAction({ action: 'shoot' });
        }
    }
});

window.addEventListener('keyup', (e) => {
    if (e.code === 'ArrowLeft' || e.code === 'KeyA') {
        keysHeld.left = false;
    } else if (e.code === 'ArrowRight' || e.code === 'KeyD') {
        keysHeld.right = false;
    } else if (e.code === 'Space' || e.code === 'ArrowUp' || e.code === 'KeyW') {
        keysHeld.shoot = false;
    }
});

window.addEventListener('blur', () => {
    keysHeld.left = false;
    keysHeld.right = false;
    keysHeld.shoot = false;
});

// --- UI Bindings ---
modeButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
        btn.blur();
        const targetMode = btn.dataset.mode;
        if (!targetMode) return;
        switchingToMode = targetMode;
        closeHumanWS();
        client.sendAction({ command: 'select_mode', mode: targetMode });
    });
});

startBtn.onclick = () => {
    startBtn.blur();
    client.sendCommand('START');
};

pauseBtn.onclick = () => {
    pauseBtn.blur();
    client.sendCommand('STOP');
};

resetBtn.onclick = () => {
    resetBtn.blur();
    client.sendCommand('RESET');
};

client.onSetup = (data) => {
    width = data.width;
    height = data.height;
    canvas.width = width * TILE_SIZE;
    canvas.height = height * TILE_SIZE;
};

client.onUpdate = (data) => {
    scoreEl.innerText = data.score;
    livesEl.innerText = data.lives;
    waveEl.innerText = data.wave;
    highScoreEl.innerText = data.high_score;

    const fwState = data._framework ? data._framework.state : 'LOBBY';
    currentSimState = fwState;
    statusEl.innerText = fwState;
    statusEl.className = 'badge ' + (fwState === 'RUNNING' ? 'badge-running' : 'badge-lobby');

    if (data.selected_mode) {
        currentMode = data.selected_mode;
        modeButtons.forEach((btn) => {
            btn.classList.toggle('active', btn.dataset.mode === currentMode);
        });
        if (switchingToMode === currentMode) {
            switchingToMode = null;
        }
    }

    const connected = data.player_id !== null && data.player_id !== undefined;
    activeAgentEl.innerText = data.active_agent_name || (connected ? `Agent #${data.player_id}` : 'None');
    wsBadgeEl.innerText = connected ? `WS #${data.player_id} CONNECTED` : 'DISCONNECTED';
    wsBadgeEl.className = 'badge ' + (connected ? 'badge-running' : 'badge-lobby');

    if (data.mode_notice) {
        modeNoticeEl.innerText = data.mode_notice;
        modeNoticeEl.hidden = false;
    } else {
        modeNoticeEl.hidden = true;
    }

    if (!switchingToMode) {
        if (currentMode === 'human' && humanWs === null) {
            connectHumanWS();
        } else if (currentMode !== 'human' && humanWs !== null) {
            closeHumanWS();
        }
    }

    draw(data);
};

// --- Canvas Rendering ---
function drawUFO(ufo) {
    if (!ufo || !ufo.active) return;
    const ux = ufo.x * TILE_SIZE + TILE_SIZE / 2;
    const uy = canvas.height - (ufo.y + 1) * TILE_SIZE + TILE_SIZE / 2;

    // Saucer dome
    ctx.fillStyle = NORD.nord7;
    ctx.beginPath();
    ctx.arc(ux, uy - 3, 9, Math.PI, 0);
    ctx.fill();

    // Saucer hull
    ctx.fillStyle = NORD.nord13;
    ctx.beginPath();
    ctx.ellipse(ux, uy + 1, 17, 6, 0, 0, Math.PI * 2);
    ctx.fill();

    // Hull lights
    ctx.fillStyle = NORD.nord11;
    [-9, 0, 9].forEach((offset) => {
        ctx.beginPath();
        ctx.arc(ux + offset, uy + 1, 2, 0, Math.PI * 2);
        ctx.fill();
    });
}

function drawAliens(aliens) {
    if (!aliens) return;
    aliens.forEach((alien) => {
        if (!alien.active) return;
        const ax = alien.x * TILE_SIZE + TILE_SIZE / 2;
        const ay = canvas.height - (alien.y + 1) * TILE_SIZE + TILE_SIZE / 2;
        const type = alien.alien_type || 'normal';

        if (alien.is_diving) {
            ctx.strokeStyle = NORD.nord12;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(ax, ay, TILE_SIZE / 2 - 2, 0, Math.PI * 2);
            ctx.stroke();
        }

        if (type === 'fast') {
            // Purple sharp diamond/winged fast alien (1.5x speed, unlocked W7+)
            ctx.fillStyle = alien.is_diving ? NORD.nord12 : NORD.nord15;
            ctx.beginPath();
            ctx.moveTo(ax, ay - 14);
            ctx.lineTo(ax + 14, ay);
            ctx.lineTo(ax + 7, ay + 12);
            ctx.lineTo(ax - 7, ay + 12);
            ctx.lineTo(ax - 14, ay);
            ctx.closePath();
            ctx.fill();

            ctx.fillStyle = NORD.nord13;
            ctx.fillRect(ax - 5, ay - 2, 3, 3);
            ctx.fillRect(ax + 2, ay - 2, 3, 3);
        } else if (type === 'armored') {
            // Steel-blue armored alien with cyan outer shield (2 HP, unlocked W5+)
            ctx.fillStyle = alien.is_diving ? NORD.nord12 : NORD.nord10;
            ctx.beginPath();
            ctx.arc(ax, ay, TILE_SIZE / 2 - 5, 0, Math.PI * 2);
            ctx.fill();

            ctx.save();
            ctx.lineWidth = 3;
            if ((alien.hp ?? 2) >= 2) {
                ctx.strokeStyle = NORD.nord8;
            } else {
                ctx.strokeStyle = NORD.nord12;
                ctx.setLineDash([5, 4]);
            }
            ctx.beginPath();
            ctx.arc(ax, ay, TILE_SIZE / 2 - 3, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();

            ctx.fillStyle = NORD.nord6;
            ctx.fillRect(ax - 5, ay - 3, 3, 3);
            ctx.fillRect(ax + 2, ay - 3, 3, 3);
        } else {
            // Classic normal red alien
            ctx.fillStyle = alien.is_diving ? NORD.nord12 : NORD.nord11;
            ctx.beginPath();
            ctx.arc(ax, ay, TILE_SIZE / 2 - 6, 0, Math.PI * 2);
            ctx.fill();

            ctx.fillStyle = NORD.nord6;
            ctx.fillRect(ax - 5, ay - 3, 2, 2);
            ctx.fillRect(ax + 3, ay - 3, 2, 2);
        }
    });
}

function draw(state) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Grid matrix dots
    ctx.fillStyle = NORD.nord2;
    for (let x = 0; x < width; x++) {
        for (let y = 0; y < height; y++) {
            ctx.beginPath();
            ctx.arc(x * TILE_SIZE + TILE_SIZE / 2, y * TILE_SIZE + TILE_SIZE / 2, 1.5, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    drawUFO(state.ufo);

    // Player lasers (yellow upward bolts)
    if (state.lasers) {
        state.lasers.forEach((laser) => {
            ctx.fillStyle = NORD.nord13;
            ctx.fillRect(
                laser.x * TILE_SIZE + TILE_SIZE / 2 - 2,
                canvas.height - (laser.y + 1) * TILE_SIZE,
                4,
                15
            );
        });
    }

    // Enemy lasers (red/orange downward plasma bolts, W3+)
    if (state.enemy_lasers) {
        state.enemy_lasers.forEach((elaser) => {
            const lx = elaser.x * TILE_SIZE + TILE_SIZE / 2 - 2;
            const ly = canvas.height - (elaser.y + 1) * TILE_SIZE;
            ctx.fillStyle = NORD.nord11;
            ctx.fillRect(lx, ly, 4, 14);
            ctx.fillStyle = NORD.nord12;
            ctx.fillRect(lx, ly + 10, 4, 4);
        });
    }

    drawAliens(state.aliens);

    // Player Spaceship
    ctx.fillStyle = NORD.nord14;
    ctx.beginPath();
    const px = state.player_x * TILE_SIZE + TILE_SIZE / 2;
    const py = canvas.height - (state.player_y + 1) * TILE_SIZE + TILE_SIZE / 2;
    ctx.moveTo(px, py - 14);
    ctx.lineTo(px - 14, py + 14);
    ctx.lineTo(px + 14, py + 14);
    ctx.closePath();
    ctx.fill();

    // Subtle thruster glow
    ctx.fillStyle = NORD.nord12;
    ctx.fillRect(px - 4, py + 14, 8, 4);

    // Game Over Screen
    if (state.game_over) {
        ctx.fillStyle = 'rgba(46, 52, 64, 0.85)';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        ctx.fillStyle = NORD.nord11;
        ctx.font = 'bold 44px Arial';
        ctx.textAlign = 'center';
        ctx.fillText('GAME OVER', canvas.width / 2, canvas.height / 2 - 50);

        ctx.fillStyle = NORD.nord6;
        ctx.font = 'bold 22px Arial';
        ctx.fillText(`Final Score: ${state.score}`, canvas.width / 2, canvas.height / 2 + 5);
        ctx.fillText(`Max Score: ${state.high_score}`, canvas.width / 2, canvas.height / 2 + 40);
        ctx.fillText(`Wave: ${state.wave}  |  UFOs: ${state.ufos_destroyed || 0}`, canvas.width / 2, canvas.height / 2 + 75);
    }
}
