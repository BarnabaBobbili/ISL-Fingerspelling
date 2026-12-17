/* Sign: the 3D signer spells typed or dictated text. */
import { $, $$, speak, toast, icon } from '/static/js/ui.js';
import { Avatar } from '/static/js/avatar.js';

let av = null, loading, active = false, current = '', recorder = null;

const clean = t => t.toUpperCase().replace(/[^A-Z0-9 ]/g, '');

function playback(active = false, paused = false) {
    $('sg-smooth').disabled = active;
    $('sg-pause').disabled = !active;
    $('sg-pause').textContent = paused ? 'Resume' : 'Pause';
}

function renderChips() {
    const t = clean($('sg-text').value);
    $('sg-chips').innerHTML = [...t].map((c, i) => c === ' ' ? '<span class="chip sp" aria-hidden="true">·</span>' : `<button type="button" class="chip" data-i="${i}" data-c="${c}">${c}</button>`).join('');
    $$('#sg-chips .chip[data-c]').forEach(ch => ch.onclick = () => {
        if (!av.info(ch.dataset.c)) { toast('Digit poses are unavailable'); return; }
        if (recorder && recorder.state !== 'inactive') recorder.stop();
        speechSynthesis.cancel();
        playback();
        av.showLetter(ch.dataset.c);
        setLetter(ch.dataset.c, t, +ch.dataset.i);
    });
}

function setLetter(ch, text, idx = -1) {
    current = ch; $('av-letter').textContent = ch || '';
    // Keep the active part of long text beside the face.
    const start = Math.max(0, Math.min(idx - 3, text.length - 7));
    $('av-word').innerHTML = [...text.slice(start, start + 7)].map((c, offset) => {
        const i = start + offset;
        return `<span class="${i === idx ? 'on' : i < idx ? 'done' : ''}">${c === ' ' ? '&nbsp;' : c}</span>`;
    }).join('');
    $$('#sg-chips .chip').forEach(c => c.classList.toggle('on', +c.dataset.i === idx));
    const info = ch && av.info(ch);
    $('av-hands').textContent = info ? (info.hands === 2 ? 'two-handed' : 'one-handed') : '';
    $('av-contact').textContent = info && info.contacts.length ? `${info.contacts.length} contact target${info.contacts.length > 1 ? 's' : ''}` : '';
}

function play(text) {
    const t = clean(text); if (!t.trim()) { toast('Type some letters or numbers first'); return; }
    if ([...t].some(c => c !== ' ' && !av.info(c))) { toast('Digit poses are unavailable'); return; }
    renderChips(); playback(true); speechSynthesis.cancel(); av.start();
    av.play(t, {
        speed: +$('sg-speed').value,
        onItem: it => { if (it.ch && it.ch !== ' ') { setLetter(it.ch, t, it.idx); if ($('sg-speak').checked) speak(it.ch, 1.1); } else if (it.end) setLetter('', t, t.length); },
        onDone: () => {
            playback();
            if (recorder && recorder.state !== 'inactive') toggleRecord();
            else if ($('sg-loop').checked && active) play($('sg-text').value);
        },
    });
}

function dictate() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) { toast('Dictation needs Chrome or Edge'); return; }
    const r = new SR(); r.lang = 'en-IN'; r.interimResults = false;
    const b = $('sg-mic'); b.disabled = true; b.lastChild.textContent = 'Listening…';
    r.onresult = e => { const t = e.results[0][0].transcript; $('sg-text').value = t.toUpperCase(); renderChips(); play(t); };
    r.onend = r.onerror = () => { b.disabled = false; b.lastChild.textContent = 'Dictate'; };
    r.start();
}

function toggleRecord() {
    const b = $('sg-rec');
    if (recorder && recorder.state !== 'inactive') { recorder.stop(); return; }
    if (!window.MediaRecorder) { toast('Recording is not supported in this browser'); return; }
    const chunks = [];
    recorder = new MediaRecorder($('av-canvas').captureStream(30), { mimeType: MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm' });
    recorder.ondataavailable = e => e.data.size && chunks.push(e.data);
    recorder.onstop = () => {
        const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(chunks, { type: 'video/webm' })); a.download = 'isl-fingerspelling-sign.webm'; a.click();
        b.classList.remove('rec'); b.innerHTML = icon('record') + 'Record a clip';
    };
    recorder.start(); b.classList.add('rec'); b.innerHTML = icon('stop') + 'Stop and save';
    play($('sg-text').value);
}

async function init() {
    av = new Avatar($('av-canvas'), { digits: true, portrait: 'maya' });
    await av.load();
    function showSigner(id) {
        const hands = av.signer === 'hands';
        $('sg-outfit-row').hidden = hands;
        $('sg-skin-row').hidden = !hands;
        $('sg-loading').textContent = av.signer === id ? '' : 'Portrait unavailable. Showing hands only.';
        $$('[data-signer]').forEach(b => b.setAttribute('aria-pressed', b.dataset.signer === av.signer));
    }
    showSigner('maya');
    $$('[data-signer]').forEach(b => b.onclick = async () => {
        const id = b.dataset.signer;
        $('sg-loading').textContent = 'Loading signer…';
        await av.setSigner(id);
        if (id === av.requested) showSigner(id);
    });
    $('sg-outfit').onchange = e => av.setOutfit(e.target.value);
    const apply = () => {
        av.useTouched = $('sg-touch').checked;
        av.showMarkers = $('sg-markers').checked;
        av.showSkeleton = $('sg-skel').checked;
        $('av-contact').hidden = !av.useTouched;
    };
    ['sg-touch', 'sg-markers', 'sg-skel'].forEach(id => $(id).onchange = () => {
        apply();
        if (current && !av.seq) av.showLetter(current);
        else av.apply(av.cur, av.currentMarks);
    });
    $('sg-skin').onchange = e => av.setSkin(e.target.value);
    av.smooth = $('sg-smooth').checked;
    $('sg-smooth').onchange = e => { av.smooth = e.target.checked; };
    $('sg-speed').oninput = e => {
        const speed = +e.target.value;
        $('sg-rate').value = speed.toFixed(1) + '×';
        av.setSpeed(speed);
    };
    $('sg-text').oninput = renderChips;
    $('sg-play').onclick = () => play($('sg-text').value);
    $('sg-pause').onclick = () => {
        const paused = av.togglePlayback();
        playback(!!av.seq, paused);
        if (paused) {
            speechSynthesis.cancel();
            if (recorder?.state === 'recording') recorder.pause();
        } else if (recorder?.state === 'paused') recorder.resume();
    };
    $('sg-stop').onclick = () => { playback(); av.stop(); speechSynthesis.cancel(); setLetter('', ''); if (recorder && recorder.state !== 'inactive') recorder.stop(); };
    $('sg-mic').onclick = dictate; $('sg-rec').onclick = toggleRecord;
    $$('[data-view-preset]').forEach(b => b.onclick = () => { av.setView(b.dataset.viewPreset); $$('[data-view-preset]').forEach(x => x.setAttribute('aria-pressed', x === b)); });
    apply(); renderChips();
    $('sg-chips').querySelector('[data-c]')?.click();
}

export default {
    async enter(params) {
        active = true;
        loading ??= init();
        await loading;
        if (!active) return;
        const q = new URLSearchParams(location.search).get('text') || (params[0] ? decodeURIComponent(params[0]) : '');
        if (q) { $('sg-text').value = q; renderChips(); play(q); history.replaceState(null, '', '#/sign'); }
        av.start();
    },
    leave() {
        active = false;
        if (av) { av.pause(); speechSynthesis.cancel(); }
    },
};
